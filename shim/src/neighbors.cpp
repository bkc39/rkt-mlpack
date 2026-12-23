#include <algorithm>
#include <cmath>
#include <memory>
#include <mlpack/core.hpp>
#include <mlpack/methods/neighbor_search/neighbor_search.hpp>
#include <mlpack/methods/range_search/range_search.hpp>
#include <numeric>
#include <stdexcept>
#include <string>
#include <utility>
#include <vector>

#include "checks.hpp"
#include "guarded.hpp"
#include "mlpackrkt.h"
#include "tree_on_stack.hpp"

// Without `x`, the queries are the fitted rows, and none finds itself.
struct mlpackrkt_neighbors {
  virtual ~mlpackrkt_neighbors() = default;
  virtual void ranked(bool furthest, const double* x, size_t rows,
                      size_t n_neighbors, double* distances,
                      int64_t* indices) const = 0;
  virtual void count_within(const double* x, size_t rows, double radius,
                            int64_t* starts) const = 0;
  virtual void within(const double* x, size_t rows, double radius,
                      const int64_t* starts, double* distances,
                      int64_t* indices) const = 0;
  virtual void write_rows(double* x, size_t rows, size_t cols) const = 0;
};

namespace {

using mlpackrkt::borrow_rows;
using mlpackrkt::require;
using mlpackrkt::require_measurable;
using mlpackrkt::thread_count;
using mlpackrkt::threads_for;

// Half the squared distance between these is the cosine distance between the
// rows that they came from.
arma::mat directions(const arma::mat& points) {
  arma::mat unit = points;
  for (size_t row = 0; row < unit.n_cols; ++row) {
    const double length = arma::norm(unit.col(row));
    if (length == 0)
      throw std::invalid_argument("X: row " + std::to_string(row) +
                                  " is all zeros, which has no cosine "
                                  "distance");
    unit.col(row) /= length;
  }
  return unit;
}

// The rows as the tree measures them, which are in `unit` for cosine distances.
template <class Metric>
const arma::mat& measured(const arma::mat& points, bool cosine,
                          arma::mat& unit) {
  require_measurable(points, Metric::Power == 2 && !cosine, "X");
  if (!cosine)
    return points;
  unit = directions(points);
  return unit;
}

// Consecutive queries. Query i fills row `rows[i]` of the results, and is point
// `self + i` of the tree, or of none when that is past the last.
struct block {
  arma::mat points;
  std::vector<size_t> rows;
  size_t self;
};

// mlpack's own policy scores a distance by its inverse, which is infinite for
// the smallest distances, and finds no row at a distance of 0.
struct furthest_first : mlpack::FurthestNS {
  static double WorstDistance() {
    return -1;
  }
  static double ConvertToScore(double distance) {
    return -distance;
  }
  static double ConvertToDistance(double score) {
    return -score;
  }
};

// mlpack's rules, but no query finds itself.
template <class Rules>
class without_self : public Rules {
 public:
  template <class... Arguments>
  explicit without_self(size_t self, Arguments&&... arguments)
      : Rules(std::forward<Arguments>(arguments)...), self_(self) {}

  double BaseCase(size_t query, size_t point) {
    return point == self_ + query ? 0 : Rules::BaseCase(query, point);
  }

 private:
  size_t self_;
};

// One of mlpack's trees, searched by its rules without its NeighborSearch and
// RangeSearch, which run on one thread and cannot be shared between threads.
template <class Metric, template <class, class, class> class Tree>
class search_tree : public mlpackrkt_neighbors {
 public:
  search_tree(const arma::mat& points, bool cosine)
      : cosine_(cosine), tree_(points.n_cols, points, rows_) {}

  void ranked(bool furthest, const double* x, size_t rows, size_t n_neighbors,
              double* distances, int64_t* indices) const override {
    if (furthest)
      ranked<furthest_first>(x, rows, n_neighbors, distances, indices);
    else
      ranked<mlpack::NearestNS>(x, rows, n_neighbors, distances, indices);
  }

  void count_within(const double* x, size_t rows, double radius,
                    int64_t* starts) const override {
    starts[0] = 0;
    each_within(x, rows, radius, [&](size_t row, const auto& found) {
      starts[row + 1] = static_cast<int64_t>(found.size());
    });
    std::partial_sum(starts, starts + rows + 1, starts);
  }

  void within(const double* x, size_t rows, double radius,
              const int64_t* starts, double* distances,
              int64_t* indices) const override {
    each_within(x, rows, radius, [&](size_t row, auto& found) {
      require(
          starts[row + 1] - starts[row] == static_cast<int64_t>(found.size()),
          "X: changed during the search");
      std::sort(found.begin(), found.end());
      int64_t next = starts[row];
      for (const auto& [distance, index] : found) {
        distances[next] = distance;
        indices[next++] = static_cast<int64_t>(index);
      }
    });
  }

  void write_rows(double* x, size_t rows, size_t cols) const override {
    const arma::mat& held = points();
    require(rows == held.n_cols && cols == held.n_rows,
            "x: expected the shape of the fitted rows");
    for (size_t n = 0; n < held.n_cols; ++n)
      std::copy(held.colptr(n), held.colptr(n) + cols, x + rows_[n] * cols);
  }

 private:
  using tree =
      Tree<Metric, mlpack::NeighborSearchStat<mlpack::NearestNS>, arma::mat>;

  const arma::mat& points() const {
    return tree_->Dataset();
  }

  // In few columns a query visits a few leaves, and in many, every row.
  int team_for(size_t queries) const {
    const size_t leaves = size_t{1} << std::min<size_t>(points().n_rows, 20);
    const size_t visited = std::min<size_t>(points().n_cols, 20 * leaves);
    return threads_for(queries * points().n_rows * visited);
  }

  double reported(double length) const {
    return cosine_ ? length * length / 2 : length;
  }

  template <class Body>
  void each_block(const double* x, size_t rows, size_t size,
                  Body&& body) const {
    const thread_count team(team_for(rows));
    if (!x) {
      tree_.for_blocks(rows, size, [&](size_t first, size_t last) {
        body(block{points().cols(first, last - 1),
                   {rows_.begin() + first, rows_.begin() + last},
                   first});
      });
      return;
    }
    const arma::mat& given = borrow_rows(x, rows, points().n_rows).points;
    arma::mat unit;
    const arma::mat& queries = measured<Metric>(given, cosine_, unit);
    tree_.for_blocks(rows, size, [&](size_t first, size_t last) {
      std::vector<size_t> order(last - first);
      std::iota(order.begin(), order.end(), first);
      body(block{queries.cols(first, last - 1), std::move(order),
                 points().n_cols});
    });
  }

  template <class Rules>
  void search(Rules& rules, const block& queries) const {
    typename tree::template SingleTreeTraverser<Rules> traverser(rules);
    // The rules only read these trees. Others, they write to.
    tree& shared = const_cast<tree&>(*tree_);
    for (size_t query = 0; query < queries.rows.size(); ++query)
      traverser.Traverse(query, shared);
  }

  template <class Sort>
  void ranked(const double* x, size_t rows, size_t n_neighbors,
              double* distances, int64_t* indices) const {
    require(n_neighbors >= 1, "n-neighbors: expected at least 1");
    require(n_neighbors <= points().n_cols - (x ? 0 : 1),
            "n-neighbors: more than the fitted rows");
    const size_t size = std::clamp<size_t>((1 << 20) / n_neighbors, 1, 256);
    each_block(x, rows, size, [&](const block& queries) {
      using rules = mlpack::NeighborSearchRules<Sort, Metric, tree>;
      Metric metric;
      without_self<rules> best(queries.self, points(), queries.points,
                               n_neighbors, metric);
      search(best, queries);
      arma::Mat<size_t> found;
      arma::mat lengths;
      best.GetResults(found, lengths);
      for (size_t query = 0; query < queries.rows.size(); ++query) {
        const size_t start = queries.rows[query] * n_neighbors;
        for (size_t i = 0; i < n_neighbors; ++i) {
          distances[start + i] = reported(lengths(i, query));
          indices[start + i] = static_cast<int64_t>(rows_[found(i, query)]);
        }
      }
    });
  }

  // Calls body(row, found) with the distance and index of each fitted row near
  // enough to the query of that row.
  template <class Body>
  void each_within(const double* x, size_t rows, double radius,
                   Body&& body) const {
    const mlpack::Range range(0, cosine_ ? std::sqrt(2 * radius) : radius);
    each_block(x, rows, 64, [&](const block& queries) {
      std::vector<std::vector<size_t>> found(queries.rows.size());
      std::vector<std::vector<double>> lengths(queries.rows.size());
      Metric metric;
      mlpack::RangeSearchRules<Metric, tree> near(
          points(), queries.points, range, found, lengths, metric);
      search(near, queries);
      for (size_t query = 0; query < queries.rows.size(); ++query) {
        std::vector<std::pair<double, size_t>> others;
        for (size_t i = 0; i < found[query].size(); ++i)
          if (found[query][i] != queries.self + query)
            others.emplace_back(reported(lengths[query][i]),
                                rows_[found[query][i]]);
        body(queries.rows[query], others);
      }
    });
  }

  const bool cosine_;
  std::vector<size_t> rows_;
  mlpackrkt::tree_on_stack<tree> tree_;
};

// Rebuilt rows are those a tree held, which for cosine distances are unit rows.
template <class Metric, template <class, class, class> class Tree>
std::unique_ptr<mlpackrkt_neighbors> make_tree(const arma::mat& points,
                                               bool cosine, bool rebuilt) {
  arma::mat unit;
  if (rebuilt)
    require_measurable(points, Metric::Power == 2, "rows");
  return std::make_unique<search_tree<Metric, Tree>>(
      rebuilt ? points : measured<Metric>(points, cosine, unit), cosine);
}

std::unique_ptr<mlpackrkt_neighbors> make_tree(const arma::mat& points,
                                               int64_t metric, bool rebuilt) {
  using namespace mlpack;
  switch (metric) {
    case MLPACKRKT_EUCLIDEAN:
      return make_tree<EuclideanDistance, KDTree>(points, false, rebuilt);
    case MLPACKRKT_MANHATTAN:
      return make_tree<ManhattanDistance, KDTree>(points, false, rebuilt);
    case MLPACKRKT_CHEBYSHEV:
      // A kd-tree's boxes raise this distance to a power, and lose neighbours.
      return make_tree<ChebyshevDistance, BallTree>(points, false, rebuilt);
    case MLPACKRKT_COSINE:
      return make_tree<EuclideanDistance, KDTree>(points, true, rebuilt);
    default:
      throw std::invalid_argument("metric: unknown code");
  }
}

}  // namespace

int mlpackrkt_neighbors_fit(mlpackrkt_call* call, const double* x, int64_t rows,
                            int64_t cols, int64_t metric,
                            mlpackrkt_neighbors** fitted) {
  return mlpackrkt::guarded(call, [&] {
    const arma::mat& points =
        borrow_rows(x, static_cast<size_t>(rows), static_cast<size_t>(cols))
            .points;
    *fitted = make_tree(points, metric, false).release();
  });
}

void mlpackrkt_neighbors_free(mlpackrkt_neighbors* fitted) {
  delete fitted;
}

int mlpackrkt_neighbors_ranked(mlpackrkt_call* call,
                               const mlpackrkt_neighbors* fitted,
                               const double* x, int64_t rows,
                               int64_t n_neighbors, int64_t furthest,
                               double* distances, int64_t* indices) {
  return mlpackrkt::guarded(call, [&] {
    fitted->ranked(furthest != 0, x, static_cast<size_t>(rows),
                   static_cast<size_t>(n_neighbors), distances, indices);
  });
}

int mlpackrkt_neighbors_count_within(mlpackrkt_call* call,
                                     const mlpackrkt_neighbors* fitted,
                                     const double* x, int64_t rows,
                                     double radius, int64_t* starts) {
  return mlpackrkt::guarded(call, [&] {
    fitted->count_within(x, static_cast<size_t>(rows), radius, starts);
  });
}

int mlpackrkt_neighbors_within(mlpackrkt_call* call,
                               const mlpackrkt_neighbors* fitted,
                               const double* x, int64_t rows, double radius,
                               const int64_t* starts, double* distances,
                               int64_t* indices) {
  return mlpackrkt::guarded(call, [&] {
    fitted->within(x, static_cast<size_t>(rows), radius, starts, distances,
                   indices);
  });
}

int mlpackrkt_neighbors_rows(mlpackrkt_call* call,
                             const mlpackrkt_neighbors* fitted, int64_t rows,
                             int64_t cols, double* x) {
  return mlpackrkt::guarded(call, [&] {
    fitted->write_rows(x, static_cast<size_t>(rows), static_cast<size_t>(cols));
  });
}

int mlpackrkt_neighbors_rebuild(mlpackrkt_call* call, const double* x,
                                int64_t rows, int64_t cols, int64_t metric,
                                mlpackrkt_neighbors** fitted) {
  return mlpackrkt::guarded(call, [&] {
    const arma::mat& points =
        borrow_rows(x, static_cast<size_t>(rows), static_cast<size_t>(cols))
            .points;
    *fitted = make_tree(points, metric, true).release();
  });
}
