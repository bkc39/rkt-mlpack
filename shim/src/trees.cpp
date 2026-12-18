#include <algorithm>
#include <cstddef>
#include <cstdint>
#include <vector>

#include "blocks.hpp"
#include "checks.hpp"
#include "flat_trees.hpp"
#include "guarded.hpp"
#include "mlpackrkt.h"

namespace {

template <class T>
void copy(const std::vector<T>& from, T* to) {
  std::copy(from.begin(), from.end(), to);
}

}  // namespace

int mlpackrkt_trees_copy(mlpackrkt_call* call, const mlpackrkt_trees* grown,
                         const mlpackrkt_tree_arrays* out) {
  return mlpackrkt::guarded(call, [&] {
    copy(grown->starts, out->starts);
    copy(grown->feature, out->feature);
    copy(grown->left, out->left);
    copy(grown->right, out->right);
    copy(grown->n_node_samples, out->n_node_samples);
    copy(grown->threshold, out->threshold);
    copy(grown->weighted_n_node_samples, out->weighted_n_node_samples);
    copy(grown->impurity, out->impurity);
    copy(grown->value, out->value);
  });
}

void mlpackrkt_trees_free(mlpackrkt_trees* grown) {
  delete grown;
}

int mlpackrkt_trees_predict(mlpackrkt_call* call,
                            const mlpackrkt_tree_arrays* trees, int64_t n_trees,
                            int64_t width, const double* x, int64_t rows,
                            int64_t cols, double* out) {
  return mlpackrkt::guarded(call, [&] {
    const arma::mat& points =
        mlpackrkt::borrow_rows(x, static_cast<size_t>(rows),
                               static_cast<size_t>(cols))
            .points;
    mlpackrkt::require_finite(points, "X");
    const auto count = static_cast<size_t>(n_trees);
    const auto w = static_cast<size_t>(width);
    // A row takes about as many steps as the bits of a tree's node count.
    const auto nodes = static_cast<uint64_t>(trees->starts[count]) / count + 1;
    const mlpackrkt::thread_count team(mlpackrkt::threads_for(
        points.n_cols * count *
        static_cast<size_t>(64 - __builtin_clzll(nodes))));
    // A tree at a time over a block of rows, which keeps it in cache; each
    // row still adds the trees in their order.
    mlpackrkt::for_blocks(points.n_cols, 256, [&](size_t first, size_t last) {
      std::fill(out + first * w, out + last * w, 0.0);
      for (size_t tree = 0; tree < count; ++tree) {
        const auto root = static_cast<size_t>(trees->starts[tree]);
        for (size_t row = first; row < last; ++row) {
          const size_t leaf =
              root + mlpackrkt::leaf_of(*trees, root, points.colptr(row));
          for (size_t c = 0; c < w; ++c)
            out[row * w + c] += trees->value[leaf * w + c];
        }
      }
      for (size_t i = first * w; i < last * w; ++i)
        out[i] /= static_cast<double>(count);
    });
  });
}
