#include <algorithm>
#include <memory>
#include <mlpack/core.hpp>
#include <mlpack/methods/neighbor_search/neighbor_search.hpp>
#include <numeric>
#include <stdexcept>
#include <string>
#include <utility>
#include <vector>

#include "blocks.hpp"
#include "checks.hpp"
#include "guarded.hpp"
#include "mlpackrkt.h"

// Without `x`, the queries are the fitted rows, and none finds itself.
struct mlpackrkt_neighbors {
  virtual ~mlpackrkt_neighbors() = default;
  virtual void ranked(bool furthest, const double* x, size_t rows,
                      size_t n_neighbors, double* distances,
                      int64_t* indices) const = 0;
};

namespace {

using mlpackrkt::borrow_rows;
using mlpackrkt::for_blocks;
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

// One of mlpack's trees, searched by its rules without its NeighborSearch,
// which runs on one thread and cannot be shared between threads.
template <class Metric, template <class, class, class> class Tree>
class search_tree : public mlpackrkt_neighbors {
 public:
  search_tree(const arma::mat& points, bool cosine)
      : cosine_(cosine), tree_(points, rows_) {}

  void ranked(bool furthest, const double* x, size_t rows, size_t n_neighbors,
              double* distances, int64_t* indices) const override {
    if (furthest)
      ranked<furthest_first>(x, rows, n_neighbors, distances, indices);
    else
      ranked<mlpack::NearestNS>(x, rows, n_neighbors, distances, indices);
  }

 private:
  using tree =
      Tree<Metric, mlpack::NeighborSearchStat<mlpack::NearestNS>, arma::mat>;

  const arma::mat& points() const {
    return tree_.Dataset();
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
      for_blocks(rows, size, [&](size_t first, size_t last) {
        body(block{points().cols(first, last - 1),
                   {rows_.begin() + first, rows_.begin() + last},
                   first});
      });
      return;
    }
    const arma::mat& given = borrow_rows(x, rows, points().n_rows).points;
    arma::mat unit;
    const arma::mat& queries = measured<Metric>(given, cosine_, unit);
    for_blocks(rows, size, [&](size_t first, size_t last) {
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
    tree& shared = const_cast<tree&>(tree_);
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

  const bool cosine_;
  std::vector<size_t> rows_;
  tree tree_;
};

template <class Metric, template <class, class, class> class Tree>
std::unique_ptr<mlpackrkt_neighbors> make_tree(const arma::mat& points,
                                               bool cosine = false) {
  arma::mat unit;
  return std::make_unique<search_tree<Metric, Tree>>(
      measured<Metric>(points, cosine, unit), cosine);
}

std::unique_ptr<mlpackrkt_neighbors> make_tree(const arma::mat& points,
                                               int64_t metric) {
  using namespace mlpack;
  switch (metric) {
    case MLPACKRKT_EUCLIDEAN:
      return make_tree<EuclideanDistance, KDTree>(points);
    case MLPACKRKT_MANHATTAN:
      return make_tree<ManhattanDistance, KDTree>(points);
    case MLPACKRKT_CHEBYSHEV:
      // A kd-tree's boxes raise this distance to a power, and lose neighbours.
      return make_tree<ChebyshevDistance, BallTree>(points);
    case MLPACKRKT_COSINE:
      return make_tree<EuclideanDistance, KDTree>(points, true);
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
    *fitted = make_tree(points, metric).release();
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
