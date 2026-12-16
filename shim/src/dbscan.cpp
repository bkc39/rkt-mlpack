#include <algorithm>
#include <atomic>
#include <mlpack/core.hpp>
#include <utility>
#include <vector>

#include "checks.hpp"
#include "guarded.hpp"
#include "mlpackrkt.h"
#include "radius_search.hpp"

namespace {

using mlpackrkt::borrow_rows;
using mlpackrkt::radius_search;
using mlpackrkt::require_finite;
using mlpackrkt::require_radius;
using mlpackrkt::require_summable;
using mlpackrkt::thread_count;
using mlpackrkt::threads_for;

// Sets of rows that threads join without a lock. A set is a tree whose root is
// its smallest row, whatever the order of the joins.
class row_sets {
 public:
  explicit row_sets(size_t rows) : parents_(rows) {
    for (size_t row = 0; row < rows; ++row)
      parents_[row].store(row, std::memory_order_relaxed);
  }

  size_t smallest(size_t row) {
    for (;;) {
      size_t parent = parents_[row].load(std::memory_order_relaxed);
      if (parent == row)
        return row;
      const size_t above = parents_[parent].load(std::memory_order_relaxed);
      parents_[row].compare_exchange_weak(parent, above,
                                          std::memory_order_relaxed);
      row = above;
    }
  }

  void join(size_t a, size_t b) {
    for (;;) {
      a = smallest(a);
      b = smallest(b);
      if (a == b)
        return;
      if (a < b)
        std::swap(a, b);
      size_t root = a;
      if (parents_[a].compare_exchange_strong(root, b,
                                              std::memory_order_relaxed))
        return;
    }
  }

 private:
  std::vector<std::atomic<size_t>> parents_;
};

// Whether each row has enough samples, or enough weight, within `eps`.
std::vector<char> find_core(const radius_search& search, double eps,
                            int64_t min_samples, const double* weight) {
  const arma::mat& points = search.points();
  std::vector<char> core(points.n_cols);
#pragma omp parallel for schedule(dynamic, 64)
  for (size_t i = 0; i < points.n_cols; ++i) {
    bool enough = false;
    if (weight) {
      double total = 0;
      search.each_within(points.colptr(i), eps, [&](size_t j) {
        total += weight[search.row(j)];
        return true;
      });
      enough = total >= static_cast<double>(min_samples);
    } else {
      int64_t count = 0;
      search.each_within(points.colptr(i), eps, [&](size_t) {
        enough = ++count >= min_samples;
        return !enough;
      });
    }
    core[search.row(i)] = enough;
  }
  return core;
}

void join_core(const radius_search& search, double eps,
               const std::vector<char>& core, row_sets& sets) {
  const arma::mat& points = search.points();
#pragma omp parallel for schedule(dynamic, 64)
  for (size_t i = 0; i < points.n_cols; ++i) {
    const size_t row = search.row(i);
    if (!core[row])
      continue;
    search.each_within(points.colptr(i), eps, [&](size_t j) {
      if (j < i && core[search.row(j)])
        sets.join(row, search.row(j));
      return true;
    });
  }
}

// A sample near several clusters joins the first of them, as in scikit-learn.
void label_border(const radius_search& search, double eps,
                  const std::vector<char>& core, int64_t* labels) {
  const arma::mat& points = search.points();
#pragma omp parallel for schedule(dynamic, 64)
  for (size_t i = 0; i < points.n_cols; ++i) {
    const size_t row = search.row(i);
    if (core[row])
      continue;
    int64_t first = -1;
    search.each_within(points.colptr(i), eps, [&](size_t j) {
      if (core[search.row(j)]) {
        const int64_t label = labels[search.row(j)];
        first = first < 0 ? label : std::min(first, label);
      }
      return true;
    });
    labels[row] = first;
  }
}

}  // namespace

// mlpack's DBSCAN marks a cluster as noise when border samples that it shares
// leave it with fewer than `min_samples`.
int mlpackrkt_dbscan_fit(mlpackrkt_call* call,
                         const mlpackrkt_dbscan_options* options,
                         const double* x, const double* sample_weight,
                         int64_t* labels, int64_t* core, int64_t* n_core) {
  return mlpackrkt::guarded(call, [&] {
    const size_t rows = static_cast<size_t>(options->rows);
    const size_t cols = static_cast<size_t>(options->cols);
    const double eps = options->eps;
    require_radius(eps, "eps");
    const arma::mat& points = borrow_rows(x, rows, cols).points;
    require_summable(points, points, "X");
    if (sample_weight)
      require_finite(borrow_rows(sample_weight, rows, 1).points,
                     "sample-weight");

    constexpr size_t kNeighbours = 100;
    const thread_count team(threads_for(rows * cols * kNeighbours));
    const radius_search search(points);
    const std::vector<char> is_core =
        find_core(search, eps, options->min_samples, sample_weight);
    row_sets sets(rows);
    join_core(search, eps, is_core, sets);

    int64_t clusters = 0;
    int64_t found = 0;
    for (size_t row = 0; row < rows; ++row) {
      if (!is_core[row])
        continue;
      const size_t smallest = sets.smallest(row);
      labels[row] = smallest == row ? clusters++ : labels[smallest];
      core[found++] = static_cast<int64_t>(row);
    }
    *n_core = found;
    label_border(search, eps, is_core, labels);
  });
}
