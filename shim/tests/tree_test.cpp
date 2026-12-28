#include <gtest/gtest.h>

#include <cmath>
#include <cstdint>
#include <limits>
#include <numeric>
#include <string>
#include <utility>
#include <vector>

#include "mlpackrkt.h"

namespace {

struct tree {
  int status = -1;
  std::string message;
  std::vector<int64_t> starts, feature, left, right, n_node_samples;
  std::vector<double> threshold, weighted_n_node_samples, impurity, value;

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

tree refused(int status, const char* message) {
  tree out;
  out.status = status;
  out.message = message;
  return out;
}

mlpackrkt_tree_options options(int64_t rows, int64_t cols,
                               int64_t criterion = MLPACKRKT_GINI,
                               int64_t n_classes = 2) {
  return {rows, cols, criterion, n_classes, 0,    1,
          cols, 0,    1,         0,         rows, MLPACKRKT_BEST};
}

tree copied(mlpackrkt_trees* grown, int64_t nodes, int64_t width,
            int64_t n_trees) {
  tree out;
  out.starts.resize(n_trees + 1);
  for (auto* v : {&out.feature, &out.left, &out.right, &out.n_node_samples})
    v->resize(nodes);
  for (auto* v : {&out.threshold, &out.weighted_n_node_samples, &out.impurity})
    v->resize(nodes);
  out.value.resize(nodes * width);
  mlpackrkt_call call = {1, {}};
  const mlpackrkt_tree_arrays arrays = out.arrays();
  EXPECT_EQ(mlpackrkt_trees_copy(&call, grown, &arrays), 0) << call.message;
  mlpackrkt_trees_free(grown);
  out.status = 0;
  return out;
}

tree classify(const mlpackrkt_tree_options& o, const std::vector<double>& x,
              const std::vector<int64_t>& y,
              const std::vector<double>& weights = {}) {
  mlpackrkt_call call = {1, {}};
  mlpackrkt_trees* grown = nullptr;
  int64_t nodes = 0;
  const int status = mlpackrkt_tree_classifier_fit(
      &call, &o, x.data(), y.data(), weights.empty() ? nullptr : weights.data(),
      &grown, &nodes);
  if (status != 0)
    return refused(status, call.message);
  return copied(grown, nodes, o.n_classes, o.n_estimators);
}

tree regress(const mlpackrkt_tree_options& o, const std::vector<double>& x,
             const std::vector<double>& y,
             const std::vector<double>& weights = {}) {
  mlpackrkt_call call = {1, {}};
  mlpackrkt_trees* grown = nullptr;
  int64_t nodes = 0;
  const int status = mlpackrkt_tree_regressor_fit(
      &call, &o, x.data(), y.data(), weights.empty() ? nullptr : weights.data(),
      &grown, &nodes);
  if (status != 0)
    return refused(status, call.message);
  return copied(grown, nodes, 1, o.n_estimators);
}

std::vector<double> predict(tree& t, int64_t n_trees, int64_t width,
                            const std::vector<double>& x, int64_t cols,
                            int64_t threads = 1) {
  mlpackrkt_call call = {threads, {}};
  const int64_t rows = static_cast<int64_t>(x.size()) / cols;
  std::vector<double> out(rows * width, -1);
  const mlpackrkt_tree_arrays arrays = t.arrays();
  EXPECT_EQ(mlpackrkt_trees_predict(&call, &arrays, n_trees, width, x.data(),
                                    rows, cols, out.data()),
            0)
      << call.message;
  return out;
}

std::vector<double> weights_on_last_rows(size_t rows, size_t weighted,
                                         double unit) {
  std::vector<double> weights(rows);
  for (size_t i = 0; i < weighted; ++i)
    weights[rows - weighted + i] = static_cast<double>(i + 1) * unit;
  return weights;
}

void expect_scaled(const tree& found, const tree& of_ones, double unit) {
  ASSERT_EQ(found.status, 0) << found.message;
  ASSERT_EQ(of_ones.status, 0) << of_ones.message;
  EXPECT_EQ(found.starts, of_ones.starts);
  EXPECT_EQ(found.feature, of_ones.feature);
  EXPECT_EQ(found.left, of_ones.left);
  EXPECT_EQ(found.right, of_ones.right);
  EXPECT_EQ(found.n_node_samples, of_ones.n_node_samples);
  EXPECT_EQ(found.threshold, of_ones.threshold);
  EXPECT_EQ(found.impurity, of_ones.impurity);
  EXPECT_EQ(found.value, of_ones.value);
  std::vector<double> weights = of_ones.weighted_n_node_samples;
  for (double& w : weights)
    w *= unit;
  EXPECT_EQ(found.weighted_n_node_samples, weights);
}

const std::vector<double> kXor = {0, 0, 0, 1, 1, 0, 1, 1};

TEST(Tree, XorIsLearntWhereNoSingleSplitHelps) {
  tree classes = classify(options(4, 2), kXor, {0, 1, 1, 0});
  EXPECT_EQ(classes.feature.size(), 7u);
  EXPECT_EQ(predict(classes, 1, 2, kXor, 2),
            (std::vector<double>{1, 0, 0, 1, 0, 1, 1, 0}));
  tree targets = regress(options(4, 2), kXor, {0, 1, 1, 0});
  EXPECT_EQ(targets.feature.size(), 7u);
  EXPECT_EQ(targets.threshold[0], 0.5);
  EXPECT_EQ(predict(targets, 1, 1, kXor, 2), (std::vector<double>{0, 1, 1, 0}));
}

TEST(Tree, ArraysAreInPreOrderWithSentinelsAtLeaves) {
  tree t = classify(options(4, 1), {1, 2, 3, 4}, {0, 1, 0, 0});
  EXPECT_EQ(t.starts, (std::vector<int64_t>{0, 5}));
  EXPECT_EQ(t.feature, (std::vector<int64_t>{0, 0, -2, -2, -2}));
  EXPECT_EQ(t.threshold, (std::vector<double>{2.5, 1.5, -2, -2, -2}));
  EXPECT_EQ(t.left, (std::vector<int64_t>{1, 2, -1, -1, -1}));
  EXPECT_EQ(t.right, (std::vector<int64_t>{4, 3, -1, -1, -1}));
  EXPECT_EQ(t.n_node_samples, (std::vector<int64_t>{4, 2, 1, 1, 2}));
}

TEST(Tree, NodesHaveSharesAndImpuritiesOfTheirWeight) {
  const std::vector<double> x = {0, 0, 0, 1};
  const std::vector<int64_t> y = {0, 1, 2, 0};
  const std::vector<double> w = {1, 2, 1, 4};
  tree gini = classify(options(4, 1, MLPACKRKT_GINI, 3), x, y, w);
  ASSERT_EQ(gini.feature.size(), 3u);
  EXPECT_EQ(gini.weighted_n_node_samples, (std::vector<double>{8, 4, 4}));
  EXPECT_EQ(gini.value, (std::vector<double>{5.0 / 8, 2.0 / 8, 1.0 / 8, 0.25,
                                             0.5, 0.25, 1, 0, 0}));
  EXPECT_DOUBLE_EQ(gini.impurity[0], 1 - (25.0 + 4 + 1) / 64);
  EXPECT_DOUBLE_EQ(gini.impurity[1], 1 - 6.0 / 16);
  EXPECT_EQ(gini.impurity[2], 0);
  tree entropy = classify(options(4, 1, MLPACKRKT_ENTROPY, 3), x, y, w);
  EXPECT_DOUBLE_EQ(entropy.impurity[1], 1.5);
  tree variance = regress(options(4, 1), {0, 0, 1, 1}, {1, 3, 10, 10});
  EXPECT_EQ(variance.value, (std::vector<double>{6, 2, 10}));
  EXPECT_EQ(variance.impurity, (std::vector<double>{16.5, 1, 0}));
}

TEST(Tree, ForestsPredictTheMeanOfTheirTrees) {
  tree first = classify(options(4, 1), {0, 1, 2, 3}, {0, 0, 1, 1});
  tree second = classify(options(4, 1), {0, 1, 2, 3}, {0, 1, 1, 1});
  tree both = first;
  const auto n = static_cast<int64_t>(first.feature.size());
  for (size_t i = 0; i < second.feature.size(); ++i) {
    both.feature.push_back(second.feature[i]);
    both.threshold.push_back(second.threshold[i]);
    both.left.push_back(second.left[i]);
    both.right.push_back(second.right[i]);
    for (int c = 0; c < 2; ++c)
      both.value.push_back(second.value[2 * i + c]);
  }
  both.starts = {0, n, n + static_cast<int64_t>(second.feature.size())};
  const std::vector<double> x = {0.2, 0.7, 1.4, 2.9};
  const std::vector<double> mean = predict(both, 2, 2, x, 1);
  EXPECT_EQ(mean, (std::vector<double>{1, 0, 0.5, 0.5, 0.5, 0.5, 0, 1}));
  std::vector<double> many(4000);
  for (size_t i = 0; i < many.size(); ++i)
    many[i] = static_cast<double>(i % 37) / 10;
  EXPECT_EQ(predict(both, 2, 2, many, 1, 1), predict(both, 2, 2, many, 1, 4));
}

TEST(Tree, WeightsWhoseMeanRoundsToZeroGrowTheTreesOfTheirMultiples) {
  const double least = std::numeric_limits<double>::denorm_min();
  for (const auto& [rows, weighted] :
       {std::pair<int64_t, size_t>{3, 1}, {200, 1}, {200, 3}}) {
    std::vector<double> x(rows), targets(rows);
    std::vector<int64_t> classes(rows);
    for (int64_t row = 0; row < rows; ++row) {
      x[row] = static_cast<double>(row);
      classes[row] = row % 2;
      targets[row] = static_cast<double>(row % 5);
    }
    const auto tiny = weights_on_last_rows(rows, weighted, least);
    const auto ones = weights_on_last_rows(rows, weighted, 1);
    ASSERT_EQ(std::accumulate(tiny.begin(), tiny.end(), 0.0) /
                  static_cast<double>(rows),
              0);
    for (int64_t splitter : {MLPACKRKT_BEST, MLPACKRKT_RANDOM}) {
      for (int64_t bootstrap : {0, 1}) {
        SCOPED_TRACE(testing::Message()
                     << rows << " rows, " << weighted << " weighted, splitter "
                     << splitter << ", bootstrap " << bootstrap);
        mlpackrkt_tree_options o = options(rows, 1);
        o.n_estimators = 5;
        o.splitter = splitter;
        o.bootstrap = bootstrap;
        expect_scaled(classify(o, x, classes, tiny),
                      classify(o, x, classes, ones), least);
        expect_scaled(regress(o, x, targets, tiny),
                      regress(o, x, targets, ones), least);
      }
    }
  }
}

TEST(Tree, FreeingNoTreesDoesNothing) {
  mlpackrkt_trees_free(nullptr);
}

TEST(Tree, RefusalsNameTheirArgument) {
  const double nan = std::numeric_limits<double>::quiet_NaN();
  EXPECT_EQ(classify(options(2, 1), {0, nan}, {0, 1}).message,
            "X: expected finite values, got +nan.0 at row 1, column 0");
  EXPECT_EQ(regress(options(3, 1), {0, 1, 2}, {0, 1, -INFINITY}).message,
            "y: expected finite values, got -inf.0 at row 2, column 0");
  EXPECT_EQ(regress(options(2, 1), {0, 1}, {0, 1e154}).message,
            "y: the values are too large for their squares");
  EXPECT_EQ(classify(options(0, 1), {}, {}).message,
            "X: expected at least 1 row");
  for (const std::vector<double>& weights :
       {std::vector<double>{0, 0}, {-1, 2}}) {
    const char* message =
        "sample-weight: expected values of at least 0, not all 0";
    EXPECT_EQ(classify(options(2, 1), {0, 1}, {0, 1}, weights).message,
              message);
    EXPECT_EQ(regress(options(2, 1), {0, 1}, {0, 1}, weights).message, message);
  }
  tree t = classify(options(2, 1), {0, 1}, {0, 1});
  mlpackrkt_call call = {1, {}};
  std::vector<double> out(2);
  const mlpackrkt_tree_arrays arrays = t.arrays();
  const double x[] = {INFINITY};
  EXPECT_EQ(mlpackrkt_trees_predict(&call, &arrays, 1, 2, x, 1, 1, out.data()),
            1);
  EXPECT_STREQ(call.message,
               "X: expected finite values, got +inf.0 at row 0, column 0");
}

}  // namespace
