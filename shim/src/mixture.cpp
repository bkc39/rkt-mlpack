#include <algorithm>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <limits>
#include <mlpack/core.hpp>
#include <mlpack/methods/gmm.hpp>
#include <string>
#include <type_traits>
#include <vector>

#include "blocks.hpp"
#include "checks.hpp"
#include "gaussians.hpp"
#include "guarded.hpp"
#include "kmeans.hpp"
#include "mlpackrkt.h"
#include "seed.hpp"

namespace {

using mlpackrkt::borrow_rows;
using mlpackrkt::covariance_of;
using mlpackrkt::diagonal;
using mlpackrkt::full;
using mlpackrkt::kmeans_found;
using mlpackrkt::regularised;
using mlpackrkt::require;
using mlpackrkt::thread_count;
using mlpackrkt::threads_for;

using options_type = mlpackrkt_gaussian_mixture_options;

constexpr double kInfinity = std::numeric_limits<double>::infinity();

template <class D>
struct mixture {
  arma::vec weights;
  std::vector<D> parts;
};

struct outputs {
  double* weights;
  double* means;
  double* covariances;
};

// rows x components: the log density of each row under each, plus the logarithm
// of its weight. Row by row, since BLAS rounds a product of matrices by how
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

constexpr size_t kBlock = 256;

// Calls body(first row, joint log densities, log densities) for each block.
template <class D, class Body>
void for_densities(const arma::mat& points, const arma::vec& weights,
                   const std::vector<D>& parts, Body&& body) {
  const size_t cols = points.n_rows;
  const size_t each = std::is_same_v<D, diagonal> ? cols : cols * cols;
  const thread_count team(threads_for(points.n_cols * parts.size() * each));
  mlpackrkt::for_blocks(points.n_cols, kBlock, [&](size_t first, size_t last) {
    const arma::mat joint = joint_log_densities(
        borrow_rows(points.colptr(first), last - first, cols).points, weights,
        parts);
    arma::vec densities;
    mlpack::LogSumExp(joint, densities);
    densities.replace(arma::datum::nan, -kInfinity);
    body(first, joint, densities);
  });
}

template <class D>
double mean_log_density(const arma::mat& points, const mixture<D>& m) {
  arma::vec all(points.n_cols);
  for_densities(points, m.weights, m.parts,
                [&](size_t first, const arma::mat&, const arma::vec& some) {
                  std::copy(some.begin(), some.end(), all.begin() + first);
                });
  double sum = 0;
  for (const double density : all)
    sum += density;
  return sum / static_cast<double>(points.n_cols);
}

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

template <class D>
mixture<D> from_clusters(const arma::mat& points, const kmeans_found& found,
                         double reg_covar) {
  const size_t clusters = found.centres.n_cols;
  const arma::uvec labels = arma::conv_to<arma::uvec>::from(found.labels);
  mixture<D> made;
  made.weights.set_size(clusters);
  for (size_t c = 0; c < clusters; ++c) {
    const arma::mat members = points.cols(arma::find(labels == c));
    made.weights[c] = static_cast<double>(members.n_cols) /
                      static_cast<double>(points.n_cols);
    covariance_of<D> covariance = spread_of<D>(members);
    mlpackrkt::add_reg_covar(covariance, reg_covar);
    made.parts.emplace_back(members.n_cols == 0
                                ? arma::vec(found.centres.col(c))
                                : arma::vec(arma::mean(members, 1)),
                            covariance);
  }
  return made;
}

// Refuses a row that no component reaches. mlpack's first step takes the weight
// from a component that reaches no row, which `regularised` must know before.
template <class D>
void require_reached(const arma::mat& points, mixture<D>& m) {
  arma::mat joint = joint_log_densities(points, m.weights, m.parts);
  joint.replace(arma::datum::nan, -kInfinity);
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
mixture<D> start(const options_type& o, const arma::mat& points,
                 const outputs& given) {
  if (o.given) {
    const mlpackrkt_gaussians model = {
        given.weights,  given.means, given.covariances,
        o.n_components, o.cols,      o.diagonal};
    return {arma::vec(given.weights, static_cast<size_t>(o.n_components)),
            mlpackrkt::distributions_of<D>(model)};
  }
  const auto clusters = static_cast<size_t>(o.n_components);
  const kmeans_found found = [&] {
    const thread_count team(threads_for(points.n_elem * clusters));
    mlpackrkt::seed_every_thread(static_cast<size_t>(o.random_state));
    return mlpackrkt::kmeans_clusters(points, clusters);
  }();
  const thread_count alone(1);
  return from_clusters<D>(points, found, o.reg_covar);
}

template <class D>
void step(const arma::mat& points, mixture<D>& m, size_t most, double stop,
          double reg_covar, int64_t& steps) {
  mlpack::EMFit<mlpack::KMeans<>, regularised, D> em(
      most + 1, stop, mlpack::KMeans<>(),
      regularised(reg_covar, m.weights, steps));
  // Without the probabilities, mlpack fits a diagonal mixture with Armadillo's
  // gmm_diag, which ignores the tolerance and hides a failure.
  em.Estimate(points, arma::vec(points.n_cols, arma::fill::ones), m.parts,
              m.weights, true);
}

template <class D>
void write(const mixture<D>& m, const outputs& out) {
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
void fit(const options_type& o, const arma::mat& points, const outputs& out,
         double* lower_bound, int64_t* n_iter) {
  mixture<D> m = start<D>(o, points, out);
  // More threads give other last bits, and cost more than they save.
  const thread_count alone(1);
  const arma::vec given = m.weights;
  if (o.given)
    require_reached(points, m);
  int64_t steps = 0;
  bool converged = false;
  if (o.max_iter == 0) {
    m.weights = given;
  } else {
    // mlpack holds the tolerance against the sum over the rows, and would take
    // no step at all with one near the largest double.
    const double stop = std::min(o.tol * static_cast<double>(points.n_cols),
                                 std::numeric_limits<double>::max() / 2);
    step(points, m, static_cast<size_t>(o.max_iter), stop, o.reg_covar, steps);
    converged = steps < o.max_iter;
    // scikit-learn sees that a step changed little only in the next one.
    if (converged)
      step(points, m, 1, 0, o.reg_covar, steps);
  }
  write(m, out);
  *lower_bound = mean_log_density(points, m);
  n_iter[0] = steps;
  n_iter[1] = converged ? 1 : 0;
}

}  // namespace

int mlpackrkt_gaussian_mixture_fit(mlpackrkt_call* call,
                                   const options_type* options, const double* x,
                                   double* weights, double* means,
                                   double* covariances, double* lower_bound,
                                   int64_t* n_iter) {
  return mlpackrkt::guarded(call, [&] {
    const options_type& o = *options;
    require(o.rows >= 2, "X: expected at least 2 rows");
    require(o.cols >= 1, "X: expected at least 1 column");
    require(o.n_components >= 1 && o.n_components <= o.rows,
            "n-components: expected at least 1, and at most the rows of X");
    require(o.max_iter >= 0, "max-iter: expected at least 0");
    require(o.tol >= 0 && std::isfinite(o.tol),
            "tol: expected a finite number of at least 0");
    require(o.reg_covar >= 0 && std::isfinite(o.reg_covar),
            "reg-covar: expected a finite number of at least 0");
    const arma::mat& points =
        borrow_rows(x, static_cast<size_t>(o.rows), static_cast<size_t>(o.cols))
            .points;
    mlpackrkt::require_summable(points, points, "X");
    const outputs out = {weights, means, covariances};
    if (o.diagonal)
      fit<diagonal>(o, points, out, lower_bound, n_iter);
    else
      fit<full>(o, points, out, lower_bound, n_iter);
  });
}

int mlpackrkt_gaussian_mixture_predict(mlpackrkt_call* call,
                                       const mlpackrkt_gaussians* model,
                                       const double* x, int64_t rows,
                                       int64_t cols, int64_t* labels,
                                       double* probabilities,
                                       double* log_densities) {
  return mlpackrkt::guarded(call, [&] {
    require(cols == model->n_features,
            "X: expected " + std::to_string(model->n_features) +
                " columns, got " + std::to_string(cols));
    const arma::mat& points =
        borrow_rows(x, static_cast<size_t>(rows), static_cast<size_t>(cols))
            .points;
    mlpackrkt::require_finite(points, "X");
    const size_t n = points.n_cols;
    std::vector<size_t> lost((n + kBlock - 1) / kBlock, n);
    mlpackrkt::with_mixture(*model, [&](const arma::vec& weights,
                                        const auto& parts) {
      for_densities(points, weights, parts,
                    [&](size_t first, const arma::mat& joint,
                        const arma::vec& densities) {
                      const size_t count = joint.n_rows, k = joint.n_cols;
                      for (size_t row = count; row-- > 0;)
                        if (densities[row] == -kInfinity)
                          lost[first / kBlock] = first + row;
                      if (log_densities)
                        std::copy(densities.begin(), densities.end(),
                                  log_densities + first);
                      if (probabilities) {
                        arma::mat shares(probabilities + first * k, k, count,
                                         false, true);
                        shares = arma::exp(joint.each_col() - densities).t();
                      }
                      if (labels)
                        for (size_t row = 0; row < count; ++row)
                          labels[first + row] =
                              static_cast<int64_t>(joint.row(row).index_max());
                    });
    });
    if (!labels && !probabilities)
      return;
    for (const size_t row : lost)
      require(row == n, "X: row " + std::to_string(row) +
                            " is too far from every component");
  });
}

int mlpackrkt_gaussian_mixture_sample(mlpackrkt_call* call,
                                      const mlpackrkt_gaussians* model,
                                      int64_t random_state, int64_t n,
                                      double* x, int64_t* components) {
  return mlpackrkt::guarded(call, [&] {
    require(n >= 1, "n-samples: expected at least 1");
    const thread_count alone(1);
    mlpackrkt::seed_every_thread(static_cast<size_t>(random_state));
    mlpackrkt::with_mixture(*model, [&](const arma::vec& weights,
                                        const auto& parts) {
      // Where its running sum rounds to more than 1, DiscreteDistribution
      // answers its last value, however unlikely that is.
      mlpack::DiscreteDistribution<> pick(std::vector<arma::vec>{weights});
      pick.Probabilities() *= 1 - static_cast<double>(weights.n_elem) *
                                      std::numeric_limits<double>::epsilon();
      arma::mat rows(x, static_cast<size_t>(model->n_features),
                     static_cast<size_t>(n), false, true);
      for (size_t row = 0; row < rows.n_cols; ++row) {
        const auto c = static_cast<size_t>(pick.Random()[0]);
        rows.col(row) = parts[c].Random();
        components[row] = static_cast<int64_t>(c);
      }
    });
  });
}

int mlpackrkt_gaussians_check(mlpackrkt_call* call,
                              const mlpackrkt_gaussians* model,
                              int64_t* component, int64_t* why) {
  return mlpackrkt::guarded(call, [&] {
    const thread_count alone(1);
    *component = -1;
    *why = 0;
    for (int64_t c = 0; c < model->n_components && *why == 0; ++c) {
      *why = mlpackrkt::flaw_of(*model, static_cast<size_t>(c));
      if (*why != 0)
        *component = c;
    }
  });
}
