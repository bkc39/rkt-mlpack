#pragma once

#include <cstddef>
#include <cstdint>
#include <mlpack/core.hpp>

#include "blocks.hpp"
#include "flat_trees.hpp"
#include "mlpackrkt.h"

namespace mlpackrkt {

template <class Split, class Boost>
void flatten_boost(const Boost& boost, size_t classes, mlpackrkt_trees& set) {
  set.width = static_cast<int64_t>(classes);
  for (size_t t = 0; t < boost.WeakLearners(); ++t) {
    flatten<Split>(boost.WeakLearner(t), set, [&](const auto& node, bool leaf) {
      const arma::vec& p = node.ClassProbabilities();
      if (leaf)
        set.value.insert(set.value.end(), p.begin(), p.end());
      else
        set.value.insert(set.value.end(), classes, 0.0);
    });
    set.weights.push_back(boost.Alpha(t));
  }
  const size_t nodes = set.feature.size();
  set.n_node_samples.resize(nodes);
  set.weighted_n_node_samples.resize(nodes);
  set.impurity.resize(nodes);
}

// As mlpack's AdaBoost::Classify: each tree adds half its weight to the first
// largest value in its leaf, then each column is divided by its sum.
inline void vote(const mlpackrkt_boosted& model, const double* x, size_t rows,
                 arma::mat& shares) {
  const mlpackrkt_tree_arrays& trees = *model.trees;
  const auto classes = static_cast<size_t>(model.n_classes);
  const auto cols = static_cast<size_t>(model.n_features);
  shares.zeros(classes, rows);
  for_blocks(rows, 256, [&](size_t first, size_t last) {
    for (size_t t = 0; t < static_cast<size_t>(model.n_trees); ++t) {
      const auto root = static_cast<size_t>(trees.starts[t]);
      for (size_t j = first; j < last; ++j) {
        const size_t leaf = root + leaf_of(trees, root, x + j * cols);
        const arma::rowvec value(trees.value + leaf * classes, classes, false,
                                 true);
        shares(value.index_max(), j) += 0.5 * model.weights[t];
      }
    }
    for (size_t j = first; j < last; ++j)
      shares.col(j) /= arma::accu(shares.col(j));
  });
}

}  // namespace mlpackrkt
