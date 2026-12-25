#include <algorithm>
#include <cmath>
#include <mlpack/core.hpp>
#include <mlpack/methods/emst/dtb.hpp>
#include <numeric>
#include <string>
#include <tuple>
#include <vector>

#include "big_stack.hpp"
#include "checks.hpp"
#include "guarded.hpp"
#include "mlpackrkt.h"
#include "ordered_distance.hpp"

namespace {

using mlpackrkt::borrow_rows;
using mlpackrkt::ordered_squared_distance;
using mlpackrkt::require;
using mlpackrkt::require_summable;

// mlpack's own distance can differ from scikit-learn's in the last bit, which
// moves a cut at a round threshold.
struct ordered_euclidean : mlpack::EuclideanDistance {
  template <class A, class B>
  static double Evaluate(const A& a, const B& b) {
    return std::sqrt(
        ordered_squared_distance(a.colptr(0), b.colptr(0), a.n_elem));
  }
};

}  // namespace

template <>
struct mlpack::IsLMetric<ordered_euclidean> {
  static const bool Value = true;
};

namespace {

struct edge {
  double length;
  size_t a;
  size_t b;
};

// The edges of the minimum spanning tree, shortest first, and by row on a tie.
std::vector<edge> spanning_tree(const arma::mat& points) {
  arma::mat found;
  mlpackrkt::on_stack(mlpackrkt::stack_for(0, 1, points.n_cols), [&] {
    mlpack::DualTreeBoruvka<ordered_euclidean>(points).ComputeMST(found);
  });
  std::vector<edge> edges(found.n_cols);
  for (size_t i = 0; i < edges.size(); ++i)
    edges[i] = {found(2, i), static_cast<size_t>(found(0, i)),
                static_cast<size_t>(found(1, i))};
  std::sort(edges.begin(), edges.end(), [](const edge& x, const edge& y) {
    return std::tie(x.length, x.a, x.b) < std::tie(y.length, y.a, y.b);
  });
  return edges;
}

// The clusters that the first merges form: node `rows + i` joins two nodes.
class merges {
 public:
  explicit merges(size_t rows) : rows_(rows), above_(2 * rows - 1) {
    std::iota(above_.begin(), above_.end(), 0);
  }

  size_t top(size_t node) {
    while (above_[node] != node) {
      above_[node] = above_[above_[node]];
      node = above_[node];
    }
    return node;
  }

  void join(size_t i, size_t a, size_t b) {
    above_[a] = above_[b] = rows_ + i;
  }

 private:
  size_t rows_;
  std::vector<size_t> above_;
};

// Labels the clusters that the first `joined` merges form from 0, the last
// formed first.
void cut(const int64_t* children, size_t rows, size_t joined, int64_t* labels) {
  const size_t nodes = rows + joined;
  std::vector<int64_t> label_of(nodes, -1);
  int64_t next = 0;
  for (size_t node = nodes; node-- > 0;) {
    if (label_of[node] < 0)
      label_of[node] = next++;
    if (node < rows)
      labels[node] = label_of[node];
    else
      for (size_t side = 0; side < 2; ++side)
        label_of[children[2 * (node - rows) + side]] = label_of[node];
  }
}

}  // namespace

int mlpackrkt_single_linkage_fit(mlpackrkt_call* call, const double* x,
                                 int64_t rows, int64_t cols, int64_t n_clusters,
                                 double threshold, int64_t* labels,
                                 int64_t* children, double* distances) {
  return mlpackrkt::guarded(call, [&] {
    require(rows >= 2,
            "X: expected at least 2 rows, got " + std::to_string(rows));
    require(n_clusters >= 0 && n_clusters <= rows,
            "n-clusters: expected at most the " + std::to_string(rows) +
                " rows of X, got " + std::to_string(n_clusters));
    const arma::mat& points = borrow_rows(x, rows, cols).points;
    require_summable(points, points, "X");

    const std::vector<edge> edges = spanning_tree(points);
    merges formed(rows);
    for (size_t i = 0; i < edges.size(); ++i) {
      const size_t a = formed.top(edges[i].a);
      const size_t b = formed.top(edges[i].b);
      formed.join(i, a, b);
      children[2 * i] = static_cast<int64_t>(std::min(a, b));
      children[2 * i + 1] = static_cast<int64_t>(std::max(a, b));
      distances[i] = edges[i].length;
    }
    const size_t joined =
        n_clusters > 0
            ? static_cast<size_t>(rows - n_clusters)
            : std::lower_bound(distances, distances + edges.size(), threshold) -
                  distances;
    cut(children, rows, joined, labels);
  });
}
