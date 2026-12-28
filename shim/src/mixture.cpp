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
#include "gaussian_em.hpp"
#include "gaussians.hpp"
#include "guarded.hpp"
#include "mlpackrkt.h"
#include "seed.hpp"

namespace {

using mlpackrkt::borrow_rows;
using mlpackrkt::diagonal;
using mlpackrkt::full;
using mlpackrkt::joint_log_densities;
using mlpackrkt::kInfinity;
using mlpackrkt::mixture;
using mlpackrkt::mixture_arrays;
using mlpackrkt::require;
using mlpackrkt::thread_count;
using mlpackrkt::threads_for;

using options_type = mlpackrkt_gaussian_mixture_options;

constexpr size_t kBlock = 256;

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
void fit(const options_type& o, const arma::mat& points,
         const mixture_arrays& arrays, double* lower_bound, int64_t* n_iter) {
  const auto found = mlpackrkt::fit_mixture<D>(points, o, arrays);
  *lower_bound = mean_log_density(points, found.model);
  n_iter[0] = found.steps;
  n_iter[1] = found.converged ? 1 : 0;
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
    const mixture_arrays arrays = {weights, means, covariances};
    if (o.diagonal)
      fit<diagonal>(o, points, arrays, lower_bound, n_iter);
    else
      fit<full>(o, points, arrays, lower_bound, n_iter);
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
                        const arma::vec largest = arma::max(joint, 1);
                        shares = arma::exp(joint.each_col() - largest).t();
                        shares.each_row() /= arma::sum(shares, 0).eval();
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
