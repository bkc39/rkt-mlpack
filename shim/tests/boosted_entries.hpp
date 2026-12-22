#pragma once

#include <gtest/gtest.h>

#include <cstdint>
#include <string>
#include <vector>

#include "mlpackrkt.h"

namespace boosted_entries {

// A fit through the entries, its trees and weights copied out as the Racket
// side copies them.
struct boosted {
  int status = -1;
  std::string message;
  int64_t n_trees = 0, n_nodes = 0, n_classes = 0, cols = 0;
  std::vector<int64_t> starts, feature, left, right, n_node_samples;
  std::vector<double> threshold, weighted_n_node_samples, impurity, value,
      weights;

  mlpackrkt_tree_arrays arrays() const {
    auto& self = const_cast<boosted&>(*this);
    return {self.starts.data(),
            self.feature.data(),
            self.left.data(),
            self.right.data(),
            self.n_node_samples.data(),
            self.threshold.data(),
            self.weighted_n_node_samples.data(),
            self.impurity.data(),
            self.value.data()};
  }
};

struct predicted {
  int status = -1;
  std::string message;
  std::vector<int64_t> labels;
  std::vector<double> probabilities;
};

inline mlpackrkt_adaboost_options options(int64_t rows, int64_t cols,
                                          int64_t n_estimators,
                                          int64_t max_depth = 1,
                                          int64_t n_classes = 2) {
  return {rows, cols, n_classes, n_estimators, MLPACKRKT_GINI, max_depth, 1, 0};
}

inline boosted fit(const mlpackrkt_adaboost_options& o,
                   const std::vector<double>& x,
                   const std::vector<int64_t>& y) {
  boosted out;
  out.n_classes = o.n_classes;
  out.cols = o.cols;
  mlpackrkt_call call = {1, {}};
  mlpackrkt_trees* grown = nullptr;
  out.status = mlpackrkt_adaboost_fit(&call, &o, x.data(), y.data(), &grown,
                                      &out.n_trees, &out.n_nodes);
  out.message = call.message;
  if (out.status != 0) {
    EXPECT_EQ(grown, nullptr);
    return out;
  }
  const auto nodes = static_cast<size_t>(out.n_nodes);
  out.starts.resize(static_cast<size_t>(out.n_trees) + 1);
  for (auto* v : {&out.feature, &out.left, &out.right, &out.n_node_samples})
    v->resize(nodes);
  for (auto* v : {&out.threshold, &out.weighted_n_node_samples, &out.impurity})
    v->resize(nodes);
  out.value.resize(nodes * static_cast<size_t>(o.n_classes));
  out.weights.resize(static_cast<size_t>(out.n_trees));
  const mlpackrkt_tree_arrays arrays = out.arrays();
  EXPECT_EQ(mlpackrkt_trees_copy(&call, grown, &arrays), 0) << call.message;
  EXPECT_EQ(mlpackrkt_adaboost_weights(&call, grown, out.weights.data()), 0)
      << call.message;
  mlpackrkt_trees_free(grown);
  return out;
}

inline predicted predict(const boosted& fitted, const std::vector<double>& x,
                         int64_t cols, int64_t threads = 1) {
  const int64_t rows = static_cast<int64_t>(x.size()) / cols;
  const int64_t k = fitted.n_classes;
  predicted out;
  out.labels.assign(static_cast<size_t>(rows), -1);
  out.probabilities.assign(static_cast<size_t>(rows * k), -1.0);
  const mlpackrkt_tree_arrays arrays = fitted.arrays();
  const mlpackrkt_boosted model = {&arrays, fitted.weights.data(),
                                   fitted.n_trees, k, fitted.cols};
  mlpackrkt_call call = {threads, {}};
  out.status =
      mlpackrkt_adaboost_predict(&call, &model, x.data(), rows, cols,
                                 out.labels.data(), out.probabilities.data());
  out.message = call.message;
  return out;
}

inline std::vector<double> line(int64_t n) {
  std::vector<double> x(static_cast<size_t>(n));
  for (int64_t i = 0; i < n; ++i)
    x[static_cast<size_t>(i)] = static_cast<double>(i);
  return x;
}

inline std::vector<int64_t> alternating(int64_t n) {
  std::vector<int64_t> y(static_cast<size_t>(n));
  for (int64_t i = 0; i < n; ++i)
    y[static_cast<size_t>(i)] = i % 2;
  return y;
}

}  // namespace boosted_entries
