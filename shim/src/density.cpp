#include <algorithm>
#include <cmath>
#include <memory>
#include <mlpack/core.hpp>
#include <mlpack/methods/kde/kde.hpp>
#include <mlpack/methods/neighbor_search/neighbor_search.hpp>
#include <stdexcept>
#include <vector>

#include "checks.hpp"
#include "guarded.hpp"
#include "mlpackrkt.h"
#include "tree_on_stack.hpp"

namespace {

// The rules for neighbours name this member, but leave a kd-tree's alone.
struct statistic : mlpack::KDEStat {
  using KDEStat::KDEStat;
  double& LastDistance() {
    return last_distance;
  }
  double last_distance = 0;
};

using metric = mlpack::EuclideanDistance;
using tree = mlpack::KDTree<metric, statistic, arma::mat>;
using nearest_rules =
    mlpack::NeighborSearchRules<mlpack::NearestNS, metric, tree>;

}  // namespace

struct mlpackrkt_density {
  explicit mlpackrkt_density(const arma::mat& points)
      : rows(points.n_cols, points, order) {}

  // Declared before `rows`, whose constructor fills it.
  std::vector<size_t> order;
  mlpackrkt::tree_on_stack<tree> rows;
};

namespace {

using mlpackrkt::borrow_rows;
using mlpackrkt::require;
using mlpackrkt::require_measurable;

// The kernels that are more than 0 at every distance are taken as shares of
// their value at the nearest row, since far from every row all of them round to
// 0. The others are 0 from the bandwidth on.
template <int64_t kind>
struct kernel {
  static constexpr bool endless =
      kind == MLPACKRKT_GAUSSIAN || kind == MLPACKRKT_EXPONENTIAL;

  double bandwidth;
  double nearest = 0;

  double Evaluate(double distance) const {
    const double scaled = distance / bandwidth;
    if constexpr (endless) {
      if (distance <= nearest)
        return 1;
      const double past = (distance - nearest) / bandwidth;
      return std::exp(kind == MLPACKRKT_GAUSSIAN
                          ? -past * (scaled + nearest / bandwidth) / 2
                          : -past);
    }
    if (distance >= bandwidth)
      return 0;
    if (kind == MLPACKRKT_EPANECHNIKOV)
      return 1 - scaled * scaled;
    return kind == MLPACKRKT_TOPHAT ? 1 : 1 - scaled;
  }

  double log_at_nearest() const {
    const double scaled = nearest / bandwidth;
    return kind == MLPACKRKT_GAUSSIAN ? -scaled * scaled / 2 : -scaled;
  }
};

// mlpack's rules only read the tree, so each block of queries has its own.
// Its KDE runs on one thread and writes to itself.
template <class Rules>
void search(Rules& rules, size_t query, const tree& rows) {
  tree::SingleTreeTraverser<Rules> traverser(rules);
  traverser.Traverse(query, const_cast<tree&>(rows));
}

template <int64_t kind>
void log_densities(const mlpackrkt::tree_on_stack<tree>& rows,
                   const arma::mat& queries, double bandwidth, double rtol,
                   double log_weight, double* densities) {
  const arma::mat& points = rows->Dataset();
  rows.for_blocks(queries.n_cols, 64, [&](size_t first, size_t last) {
    const arma::mat block = queries.cols(first, last - 1);
    const size_t count = block.n_cols;
    metric distance;
    arma::Mat<size_t> found;
    arma::mat nearest(1, count, arma::fill::zeros);
    if (kernel<kind>::endless) {
      nearest_rules near(points, block, 1, distance);
      for (size_t query = 0; query < count; ++query)
        search(near, query, *rows);
      near.GetResults(found, nearest);
    }
    kernel<kind> shares = {bandwidth};
    arma::vec sums(count, arma::fill::zeros);
    // Neither an absolute error nor Monte Carlo estimates.
    mlpack::KDERules<metric, kernel<kind>, tree> sum(points, block, sums, rtol,
                                                     0, 0, 0, 0, 0, distance,
                                                     shares, false, false);
    for (size_t query = 0; query < count; ++query) {
      shares.nearest = nearest(query);
      search(sum, query, *rows);
      densities[first + query] =
          log_weight + shares.log_at_nearest() + std::log(sums(query));
    }
  });
}

int fit_named(mlpackrkt_call* call, const double* x, int64_t rows, int64_t cols,
              mlpackrkt_density** fitted, const char* name) {
  return mlpackrkt::guarded(call, [&] {
    const arma::mat& points =
        borrow_rows(x, static_cast<size_t>(rows), static_cast<size_t>(cols))
            .points;
    require_measurable(points, true, name);
    *fitted = new mlpackrkt_density(points);
  });
}

}  // namespace

int mlpackrkt_density_fit(mlpackrkt_call* call, const double* x, int64_t rows,
                          int64_t cols, mlpackrkt_density** fitted) {
  return fit_named(call, x, rows, cols, fitted, "X");
}

void mlpackrkt_density_free(mlpackrkt_density* fitted) {
  delete fitted;
}

int mlpackrkt_density_log(mlpackrkt_call* call, const mlpackrkt_density* fitted,
                          const double* x, int64_t rows, int64_t kernel,
                          double bandwidth, double rtol, double log_weight,
                          double* densities) {
  return mlpackrkt::guarded(call, [&] {
    const tree& points = *fitted->rows;
    const arma::mat& queries =
        borrow_rows(x, static_cast<size_t>(rows), points.Dataset().n_rows)
            .points;
    require_measurable(queries, true, "X");
    require(bandwidth > 0, "bandwidth: expected more than 0");
    require(rtol >= 0 && rtol <= 1, "rtol: expected from 0 to 1");
    const mlpackrkt::thread_count team(
        mlpackrkt::threads_for(queries.n_cols * points.Dataset().n_cols *
                               (points.Dataset().n_rows + 16)));
    const auto estimate = [&] {
      switch (kernel) {
        case MLPACKRKT_GAUSSIAN:
          return log_densities<MLPACKRKT_GAUSSIAN>;
        case MLPACKRKT_TOPHAT:
          return log_densities<MLPACKRKT_TOPHAT>;
        case MLPACKRKT_EPANECHNIKOV:
          return log_densities<MLPACKRKT_EPANECHNIKOV>;
        case MLPACKRKT_EXPONENTIAL:
          return log_densities<MLPACKRKT_EXPONENTIAL>;
        case MLPACKRKT_LINEAR:
          return log_densities<MLPACKRKT_LINEAR>;
        default:
          throw std::invalid_argument("kernel: unknown code");
      }
    }();
    estimate(fitted->rows, queries, bandwidth, rtol, log_weight, densities);
  });
}

int mlpackrkt_density_rows(mlpackrkt_call* call,
                           const mlpackrkt_density* fitted, int64_t rows,
                           int64_t cols, double* x) {
  return mlpackrkt::guarded(call, [&] {
    mlpackrkt::copy_in_given_order(fitted->rows->Dataset(), fitted->order, x,
                                   static_cast<size_t>(rows),
                                   static_cast<size_t>(cols));
  });
}

int mlpackrkt_density_rebuild(mlpackrkt_call* call, const double* x,
                              int64_t rows, int64_t cols,
                              mlpackrkt_density** fitted) {
  return fit_named(call, x, rows, cols, fitted, "rows");
}
