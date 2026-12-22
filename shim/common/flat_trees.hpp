#pragma once

#include <cstddef>
#include <cstdint>
#include <mlpack/core.hpp>
#include <utility>
#include <vector>

#include "mlpackrkt.h"

struct mlpackrkt_trees {
  int64_t width;
  std::vector<int64_t> starts{0}, feature, left, right, n_node_samples;
  std::vector<double> threshold, weighted_n_node_samples, impurity, value;
  std::vector<double> weights;  // AdaBoost's alpha for each tree

  mlpackrkt_tree_arrays arrays() {
    return {starts.data(),
            feature.data(),
            left.data(),
            right.data(),
            n_node_samples.data(),
            threshold.data(),
            weighted_n_node_samples.data(),
            impurity.data(),
            value.data()};
  }
};

namespace mlpackrkt {

// The leaf of the tree whose root is node `root` that `row` reaches, counted
// from the root.
inline size_t leaf_of(const mlpackrkt_tree_arrays& trees, size_t root,
                      const double* row) {
  size_t node = 0;
  while (trees.left[root + node] >= 0)
    node = static_cast<size_t>(row[trees.feature[root + node]] <=
                                       trees.threshold[root + node]
                                   ? trees.left[root + node]
                                   : trees.right[root + node]);
  return node;
}

struct no_visit {
  template <class Node>
  void operator()(const Node&, bool) const {}
};

// Appends mlpack's tree to the set in pre-order, without recursion, and calls
// visit(node, leaf) once a node's arrays are pushed. The threshold is in the
// split's auxiliary information, a base of every node.
template <class Split, class Tree, class Visit = no_visit>
void flatten(const Tree& root, mlpackrkt_trees& set, Visit&& visit = Visit()) {
  const size_t first = set.feature.size();
  constexpr size_t kNone = SIZE_MAX;
  std::vector<std::pair<const Tree*, size_t>> pending{{&root, kNone}};
  while (!pending.empty()) {
    const auto [node, parent] = pending.back();
    pending.pop_back();
    const auto index = static_cast<int64_t>(set.feature.size() - first);
    if (parent != kNone)
      set.right[parent] = index;
    const bool leaf = node->NumChildren() == 0;
    const auto& split =
        static_cast<const typename Split::AuxiliarySplitInfo&>(*node);
    set.feature.push_back(leaf ? -2
                               : static_cast<int64_t>(node->SplitDimension()));
    set.threshold.push_back(leaf ? -2.0 : split.threshold);
    set.left.push_back(leaf ? -1 : index + 1);
    set.right.push_back(-1);
    visit(*node, leaf);
    if (!leaf) {
      pending.emplace_back(&node->Child(1), set.right.size() - 1);
      pending.emplace_back(&node->Child(0), kNone);
    }
  }
  set.starts.push_back(static_cast<int64_t>(set.feature.size()));
}

inline void append(mlpackrkt_trees& set, const mlpackrkt_trees& trees) {
  const auto join = [](auto& to, const auto& from) {
    to.insert(to.end(), from.begin(), from.end());
  };
  const int64_t offset = set.starts.back();
  for (auto start = trees.starts.begin() + 1; start != trees.starts.end();
       ++start)
    set.starts.push_back(offset + *start);
  join(set.feature, trees.feature);
  join(set.left, trees.left);
  join(set.right, trees.right);
  join(set.n_node_samples, trees.n_node_samples);
  join(set.threshold, trees.threshold);
  join(set.weighted_n_node_samples, trees.weighted_n_node_samples);
  join(set.impurity, trees.impurity);
  join(set.value, trees.value);
  set.width = trees.width;
}

// For each node of the last tree, the rows of weight above 0 that reach it,
// their weight, and a column of sums of what `add` gives for each. A leaf adds
// its rows in row order, and an inner node its children's sums, last node
// first, so that a fit repeats exactly.
template <class Add>
arma::mat tally(mlpackrkt_trees& set, const arma::mat& points,
                const arma::rowvec& weights, size_t terms, Add&& add) {
  const auto first = static_cast<size_t>(set.starts[set.starts.size() - 2]);
  const size_t nodes = set.feature.size() - first;
  set.n_node_samples.resize(first + nodes);
  set.weighted_n_node_samples.resize(first + nodes);
  int64_t* n = &set.n_node_samples[first];
  double* weight = &set.weighted_n_node_samples[first];
  arma::mat sums(terms, nodes, arma::fill::zeros);
  for (size_t row = 0; row < points.n_cols; ++row) {
    if (!(weights[row] > 0))
      continue;
    const size_t leaf = leaf_of(set.arrays(), first, points.colptr(row));
    n[leaf] += 1;
    weight[leaf] += weights[row];
    add(row, weights[row], sums.colptr(leaf));
  }
  for (size_t node = nodes; node-- > 0;) {
    const auto left = static_cast<size_t>(set.left[first + node]);
    const auto right = static_cast<size_t>(set.right[first + node]);
    if (set.left[first + node] < 0)
      continue;
    n[node] = n[left] + n[right];
    weight[node] = weight[left] + weight[right];
    sums.col(node) = sums.col(left) + sums.col(right);
  }
  return sums;
}

}  // namespace mlpackrkt
