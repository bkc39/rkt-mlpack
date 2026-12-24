#include <gtest/gtest.h>

#include <atomic>
#include <cfloat>
#include <cmath>
#include <cstdint>
#include <mlpack/core.hpp>
#include <mlpack/methods/decision_tree.hpp>
#include <random>
#include <stdexcept>
#include <tuple>
#include <vector>

#include "best_split.hpp"
#include "blocks.hpp"
#include "column_draw.hpp"
#include "flat_trees.hpp"
#include "guarded.hpp"
#include "mlpackrkt.h"

namespace {

using mlpackrkt::random_threshold;
using mlpackrkt::this_tree;

// Takes the rows that go left, as the gains of best_split.hpp do.
struct sides {
  size_t left = 0;
  void start(const arma::uvec&, size_t m) {
    left = m - 1;
  }
  double value() const {
    return static_cast<double>(left);
  }
};

TEST(Forest, ARandomThresholdIsDrawnBetweenTheLeastAndGreatest) {
  mlpackrkt::seed_tree(this_tree().generator, 3, 0, 0);
  std::mt19937_64 copy = this_tree().generator;
  const double u = static_cast<double>(copy() >> 11) * 0x1.0p-53;
  const arma::rowvec x = {4, 1, 9, 2};
  sides gain;
  double t = 0, scaled = 0;
  ASSERT_TRUE(random_threshold::search(x, 1, gain, t, scaled));
  EXPECT_EQ(t, u * 9 + (1 - u) * 1);
  EXPECT_EQ(gain.left, static_cast<size_t>(arma::accu(x <= t)));
  const double next = std::nextafter(1.0, 2.0);
  for (int draw = 0; draw < 100; ++draw) {
    ASSERT_TRUE(
        random_threshold::search(arma::rowvec{next, 1}, 1, gain, t, scaled));
    EXPECT_EQ(t, 1.0);
  }
  for (int draw = 0; draw < 100; ++draw) {
    ASSERT_TRUE(random_threshold::search(arma::rowvec{-1.7e308, 1.7e308}, 1,
                                         gain, t, scaled));
    EXPECT_TRUE(-1.7e308 <= t && t < 1.7e308);
  }
}

TEST(Forest, AThresholdLeavingTooFewRowsGivesNoSplitButTheColumnVaried) {
  mlpackrkt::seed_tree(this_tree().generator, 3, 0, 0);
  sides gain;
  double t = 0, scaled = 0;
  this_tree().varied = false;
  EXPECT_FALSE(random_threshold::search(arma::rowvec{0, 10, 10, 10, 10}, 2,
                                        gain, t, scaled));
  EXPECT_TRUE(this_tree().varied);
  this_tree().varied = false;
  EXPECT_FALSE(
      random_threshold::search(arma::rowvec{5, 5, 5}, 1, gain, t, scaled));
  EXPECT_FALSE(this_tree().varied);
}

TEST(Forest, OfRandomSplitsTheBestWinsAndALaterEqualOneDoesNot) {
  using split = mlpackrkt::random_split<mlpack::GiniGain>;
  mlpackrkt::seed_tree(this_tree().generator, 5, 0, 0);
  const arma::Row<size_t> labels = {0, 0, 1, 1};
  const arma::rowvec weights(4, arma::fill::ones);
  split::AuxiliarySplitInfo aux;
  arma::vec info;
  const auto offer = [&](const arma::rowvec& column) {
    return split::SplitIfBetter<true>(-0.5, column, labels, 2, weights, 1, 0.0,
                                      info, aux);
  };
  EXPECT_LT(offer({0, 5, 5, 5}), 0);  // three rows on one side
  EXPECT_LT(offer({0, 0, 1, 1}), 0);  // every threshold separates the classes
  const double threshold = aux.threshold;
  EXPECT_EQ(offer({10, 10, 11, 11}), DBL_MAX);
  EXPECT_EQ(aux.threshold, threshold);
  EXPECT_TRUE(0 <= threshold && threshold < 1);
}

struct fitted {
  std::vector<int64_t> starts, feature, left, right, n_node_samples;
  std::vector<double> threshold, weighted_n_node_samples, impurity, value;

  fitted(const mlpackrkt_tree_options& o, const std::vector<double>& x,
         const std::vector<int64_t>& y, const double* weights = nullptr,
         int64_t threads = 4) {
    mlpackrkt_call call = {threads, {}};
    mlpackrkt_trees* grown = nullptr;
    int64_t nodes = 0;
    EXPECT_EQ(mlpackrkt_tree_classifier_fit(&call, &o, x.data(), y.data(),
                                            weights, &grown, &nodes),
              0)
        << call.message;
    starts.resize(o.n_estimators + 1);
    for (auto* v : {&feature, &left, &right, &n_node_samples})
      v->resize(nodes);
    for (auto* v : {&threshold, &weighted_n_node_samples, &impurity})
      v->resize(nodes);
    value.resize(nodes * o.n_classes);
    const mlpackrkt_tree_arrays out = arrays();
    EXPECT_EQ(mlpackrkt_trees_copy(&call, grown, &out), 0) << call.message;
    mlpackrkt_trees_free(grown);
  }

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

  auto all() const {
    return std::tie(starts, feature, left, right, n_node_samples, threshold,
                    weighted_n_node_samples, impurity, value);
  }

  // Tree t's arrays but n_node_samples, which counts distinct rows.
  std::vector<double> tree(size_t t) const {
    std::vector<double> out;
    for (auto i = starts[t]; i < starts[t + 1]; ++i) {
      out.insert(out.end(),
                 {static_cast<double>(feature[i]), threshold[i],
                  static_cast<double>(left[i]), static_cast<double>(right[i]),
                  weighted_n_node_samples[i], impurity[i], value[2 * i],
                  value[2 * i + 1]});
    }
    return out;
  }
};

struct noisy {
  std::vector<double> x;
  std::vector<int64_t> y;
  noisy(size_t rows, size_t cols) : x(rows * cols), y(rows) {
    std::mt19937_64 generator(1);
    for (double& v : x)
      v = static_cast<double>(generator() >> 11) * 0x1.0p-53;
    for (size_t row = 0; row < rows; ++row)
      y[row] = x[row * cols] + x[row * cols + 1] > 1;
  }
};

// Where no two splits tie, as in nodes of 10 rows or more here, the order of
// the columns changes nothing, so the decision tree, grown from stream
// (seed, 0, 0), stands for tree t.
TEST(Forest, TreeTOfABootstrapIsTheTreeOfItsDrawnCounts) {
  const int64_t rows = 200, cols = 3, seed = 9;
  const noisy data(rows, cols);
  std::vector<double> user(rows);
  for (int64_t row = 0; row < rows; ++row)
    user[row] = 0.25 * static_cast<double>(1 + row % 5);
  mlpackrkt_tree_options o = {rows, cols,          MLPACKRKT_GINI, 2, 4,
                              10,   cols,          seed,           3, 1,
                              150,  MLPACKRKT_BEST};
  for (const double* weights : {static_cast<const double*>(nullptr),
                                static_cast<const double*>(user.data())}) {
    const fitted forest(o, data.x, data.y, weights);
    for (uint32_t t = 0; t < 3; ++t) {
      std::mt19937_64 generator;
      mlpackrkt::seed_tree(generator, seed, t, 1);
      std::vector<double> counts(rows);
      for (int64_t draw = 0; draw < o.max_samples; ++draw)
        counts[mlpackrkt::below(generator, rows)] += 1;
      for (int64_t row = 0; row < rows; ++row)
        counts[row] *= weights ? weights[row] : 1;
      mlpackrkt_tree_options one = o;
      one.n_estimators = 1;
      one.bootstrap = 0;
      const fitted tree(one, data.x, data.y, counts.data());
      EXPECT_EQ(forest.tree(t), tree.tree(0)) << "tree " << t;
    }
  }
}

// The root's draws: the order of the one column, then its threshold. Either
// way of fusing a product with the sum moves some of the thresholds.
TEST(Forest, AFittedThresholdIsTheProductsAddedWithoutFusing) {
  const double lo = 0.1234567, hi = 2.9876543;
  const std::vector<double> x = {lo, hi, 0.35, 0.7};
  const std::vector<int64_t> y = {0, 1, 0, 1};
  int first_fused = 0, second_fused = 0;
  for (int64_t seed = 0; seed < 200; ++seed) {
    const mlpackrkt_tree_options o = {
        4, 1, MLPACKRKT_GINI, 2, 1, 1, 1, seed, 1, 0, 4, MLPACKRKT_RANDOM};
    std::mt19937_64 generator;
    mlpackrkt::seed_tree(generator, static_cast<uint64_t>(seed), 0, 0);
    generator();
    const double u = static_cast<double>(generator() >> 11) * 0x1.0p-53;
    const double unfused = u * hi + (1 - u) * lo;
    first_fused += std::fma(u, hi, (1 - u) * lo) != unfused;
    second_fused += std::fma(1 - u, lo, u * hi) != unfused;
    EXPECT_EQ(fitted(o, x, y).threshold[0], unfused) << "seed " << seed;
  }
  EXPECT_GT(first_fused, 0);
  EXPECT_GT(second_fused, 0);
}

// Enough work for a team of 4, whose trees finish in any order.
TEST(Forest, TreesJoinInTheirOrderOnAnyNumberOfThreads) {
  const int64_t rows = 2000, cols = 8, trees = 256;
  const noisy data(rows, cols);
  const mlpackrkt_tree_options o = {
      rows, cols, MLPACKRKT_GINI, 2, 0,    1,
      3,    0,    trees,          1, rows, MLPACKRKT_BEST};
  const fitted one(o, data.x, data.y, nullptr, 1);
  const fitted four(o, data.x, data.y, nullptr, 4);
  EXPECT_TRUE(one.all() == four.all());
}

TEST(Forest, AppendedTreesFollowEachOther) {
  mlpackrkt_trees a, b;
  a.width = b.width = 1;
  a.starts = {0, 1};
  a.feature = {-2};
  a.value = {0.5};
  b.starts = {0, 3};
  b.feature = {0, -2, -2};
  b.value = {1, 2, 3};
  mlpackrkt_trees set;
  set.width = 0;
  mlpackrkt::append(set, a);
  mlpackrkt::append(set, b);
  EXPECT_EQ(set.starts, (std::vector<int64_t>{0, 1, 4}));
  EXPECT_EQ(set.feature, (std::vector<int64_t>{-2, 0, -2, -2}));
  EXPECT_EQ(set.value, (std::vector<double>{0.5, 1, 2, 3}));
  EXPECT_EQ(set.width, 1);
}

TEST(Forest, APredictionIsTheMeanOfTheTreesInTheirOrder) {
  const int64_t rows = 600, cols = 3, trees = 7;
  const noisy data(rows, cols);
  const mlpackrkt_tree_options o = {
      rows, cols, MLPACKRKT_GINI, 2, 0,    1,
      1,    0,    trees,          0, rows, MLPACKRKT_RANDOM};
  fitted forest(o, data.x, data.y);
  const mlpackrkt_tree_arrays arrays = forest.arrays();
  std::vector<double> mean(2 * rows);
  for (int64_t row = 0; row < rows; ++row) {
    for (size_t t = 0; t < trees; ++t) {
      const auto root = static_cast<size_t>(forest.starts[t]);
      const size_t leaf =
          root + mlpackrkt::leaf_of(arrays, root, &data.x[row * cols]);
      for (size_t c = 0; c < 2; ++c)
        mean[2 * row + c] += forest.value[2 * leaf + c];
    }
    for (size_t c = 0; c < 2; ++c)
      mean[2 * row + c] /= trees;
  }
  for (int64_t threads : {1, 4}) {
    mlpackrkt_call call = {threads, {}};
    std::vector<double> out(2 * rows);
    ASSERT_EQ(mlpackrkt_trees_predict(&call, &arrays, trees, 2, data.x.data(),
                                      rows, cols, out.data()),
              0);
    EXPECT_EQ(out, mean);
  }
}

TEST(Forest, AnExceptionInOneBlockArrivesAfterTheOthersRan) {
  const mlpackrkt::thread_count team(4);
  std::vector<std::atomic<int>> ran(64);
  EXPECT_THROW(mlpackrkt::for_blocks(64, 1,
                                     [&](size_t item, size_t) {
                                       if (item == 5)
                                         throw std::runtime_error("item 5");
                                       ran[item] = 1;
                                     }),
               std::runtime_error);
  for (size_t item = 0; item < ran.size(); ++item)
    EXPECT_EQ(ran[item], item == 5 ? 0 : 1) << item;
}

}  // namespace
