#pragma once

#include <algorithm>
#include <cstddef>
#include <mlpack/core.hpp>
#include <utility>
#include <vector>

#include "ordered_distance.hpp"
#include "tree_on_stack.hpp"

namespace mlpackrkt {

// mlpack's kd-tree, searched without its RangeSearch, which holds every pair of
// neighbours in memory and cannot be shared between threads.
class radius_search {
 public:
  explicit radius_search(const arma::mat& points)
      : tree_(points.n_cols, points, rows_) {}

  // The points in the tree's order, where neighbours are close in memory.
  const arma::mat& points() const {
    return tree_->Dataset();
  }
  // The row of X that points().col(i) came from.
  size_t row(size_t i) const {
    return rows_[i];
  }

  // Calls visit(i) for each points().col(i) at most `radius` from `point`,
  // until it returns false. The order depends only on the points. Call only
  // inside parallel_for: a deep tree needs its threads' stacks.
  template <class Visit>
  void each_within(const double* point, double radius, Visit&& visit) const {
    descend(*tree_, point, radius * radius, visit);
  }

  // Calls body(i) for each i below `count`, `block` in a row on one thread.
  template <class Body>
  void parallel_for(size_t count, size_t block, Body&& body) const {
    tree_.for_blocks(count, block, [&](size_t first, size_t last) {
      for (size_t i = first; i < last; ++i)
        body(i);
    });
  }

 private:
  using tree = mlpack::KDTree<mlpack::EuclideanDistance, mlpack::EmptyStatistic,
                              arma::mat>;

  static double squared_gap(const tree& node, const double* point) {
    double total = 0;
    for (size_t col = 0; col < node.Bound().Dim(); ++col) {
      const auto& side = node.Bound()[col];
      const double gap =
          std::max({side.Lo() - point[col], point[col] - side.Hi(), 0.0});
      total += gap * gap;
    }
    return total;
  }

  template <class Visit>
  static bool descend(const tree& node, const double* point,
                      double squared_radius, Visit& visit) {
    // The margin covers a compiler that rounds the two sums differently, so
    // that no point on the boundary is missed.
    if (squared_gap(node, point) > squared_radius * (1 + 1e-9))
      return true;
    if (!node.IsLeaf())
      return descend(*node.Left(), point, squared_radius, visit) &&
             descend(*node.Right(), point, squared_radius, visit);
    const arma::mat& points = node.Dataset();
    for (size_t i = node.Begin(); i < node.Begin() + node.Count(); ++i)
      if (ordered_squared_distance(point, points.colptr(i), points.n_rows) <=
              squared_radius &&
          !visit(i))
        return false;
    return true;
  }

  std::vector<size_t> rows_;
  tree_on_stack<tree> tree_;
};

}  // namespace mlpackrkt
