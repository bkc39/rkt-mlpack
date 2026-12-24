#include <gtest/gtest.h>
#include <pthread.h>

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <mlpack/core.hpp>
#include <mlpack/methods/decision_tree.hpp>
#include <set>
#include <utility>
#include <vector>

#include "best_split.hpp"
#include "column_draw.hpp"
#include "mlpackrkt.h"

namespace {

using mlpackrkt::best_split;
using mlpackrkt::column_draw;
using split = best_split<mlpack::GiniGain>;
using ours = mlpack::DecisionTree<mlpack::GiniGain, best_split,
                                  mlpack::AllCategoricalSplit, column_draw>;
using theirs = mlpack::DecisionTree<mlpack::GiniGain>;

size_t leaves(const ours& t) {
  size_t sum = t.NumChildren() == 0;
  for (size_t i = 0; i < t.NumChildren(); ++i)
    sum += leaves(t.Child(i));
  return sum;
}

template <class Tree>
size_t root_children(const arma::mat& x, const arma::Row<size_t>& y,
                     size_t leaf) {
  const arma::rowvec weights(y.n_elem, arma::fill::ones);
  return Tree(x, y, 2, weights, leaf, 0.0).NumChildren();
}

TEST(TreeSplit, TheLastClassificationSplitIsTried) {
  const arma::mat two = {{0, 1}};
  EXPECT_EQ(root_children<theirs>(two, {0, 1}, 1), 0u);
  EXPECT_EQ(root_children<ours>(two, {0, 1}, 1), 2u);
  const arma::mat six = {{0, 1, 2, 3, 4, 5}};
  EXPECT_EQ(root_children<theirs>(six, {0, 0, 0, 1, 1, 1}, 3), 0u);
  EXPECT_EQ(root_children<ours>(six, {0, 0, 0, 1, 1, 1}, 3), 2u);
}

TEST(TreeSplit, ThresholdsLieHalfwayButNeverOnTheUpperValue) {
  EXPECT_EQ(mlpackrkt::threshold_between(-1.7e308, 1.7e308), 0);
  EXPECT_EQ(mlpackrkt::threshold_between(1.5e308, 1.7e308), 1.6e308);
  EXPECT_TRUE(std::isinf((1.5e308 + 1.7e308) / 2));
  const double a = 0.1;
  EXPECT_EQ(mlpackrkt::threshold_between(a, std::nextafter(a, 1.0)), a);
}

TEST(TreeSplit, TheSplitInfoHoldsTheThreshold) {
  const arma::mat x = {{3, 1, 2, 4}};
  const arma::rowvec weights(4, arma::fill::ones);
  const ours t(x, arma::Row<size_t>{1, 0, 0, 1}, 2, weights, 1, 0.0, 0,
               column_draw(1));
  ASSERT_EQ(t.NumChildren(), 2u);
  EXPECT_EQ(t.ClassProbabilities()[0],
            static_cast<const split::AuxiliarySplitInfo&>(t).threshold);
  EXPECT_EQ(t.ClassProbabilities()[0], 2.5);
  EXPECT_EQ(leaves(t), 2u);
}

// The columns a node tries, with `varied` set once the first is tried.
std::vector<size_t> drawn(column_draw& draw, bool varies = false) {
  std::vector<size_t> columns;
  for (size_t c = draw.Begin(); c != draw.End(); c = draw.Next()) {
    columns.push_back(c);
    mlpackrkt::this_tree().varied = varies;
  }
  return columns;
}

TEST(TreeSplit, EveryColumnIsTriedInADrawnOrder) {
  mlpackrkt::seed_tree(mlpackrkt::this_tree().generator, 7, 0, 0);
  column_draw all(5), more(9);
  all.Dimensions() = more.Dimensions() = 5;
  std::set<std::vector<size_t>> orders;
  for (int node = 0; node < 200; ++node) {
    for (column_draw* draw : {&all, &more}) {
      std::vector<size_t> columns = drawn(*draw, true);
      orders.insert(columns);
      std::sort(columns.begin(), columns.end());
      EXPECT_EQ(columns, (std::vector<size_t>{0, 1, 2, 3, 4}));
    }
  }
  EXPECT_GT(orders.size(), 50u);
}

TEST(TreeSplit, DrawnColumnsAreDistinctAndRepeat) {
  column_draw draw(3);
  draw.Dimensions() = 10;
  std::vector<std::vector<size_t>> first, again, other;
  for (auto [seed, draws] :
       {std::pair{11, &first}, std::pair{11, &again}, std::pair{12, &other}}) {
    mlpackrkt::seed_tree(mlpackrkt::this_tree().generator, seed, 0, 0);
    for (int node = 0; node < 10000; ++node)
      draws->push_back(drawn(draw, true));
  }
  EXPECT_EQ(first, again);
  EXPECT_NE(first, other);
  std::vector<size_t> counts(10);
  for (const std::vector<size_t>& columns : first) {
    ASSERT_EQ(columns.size(), 3u);
    EXPECT_EQ(std::set<size_t>(columns.begin(), columns.end()).size(), 3u);
    for (size_t c : columns)
      ++counts[c];
  }
  for (size_t count : counts)
    EXPECT_NEAR(count / 10000.0, 0.3, 0.05);
}

TEST(TreeSplit, ANodeGoesOnUntilAColumnVaries) {
  column_draw draw(3);
  draw.Dimensions() = 10;
  EXPECT_EQ(drawn(draw, false).size(), 10u);
  EXPECT_EQ(drawn(draw, true).size(), 3u);
  std::vector<size_t> columns;
  for (size_t c = draw.Begin(); c != draw.End(); c = draw.Next()) {
    columns.push_back(c);
    mlpackrkt::this_tree().varied = columns.size() == 5;
  }
  EXPECT_EQ(columns.size(), 5u);
}

void* chain(void* fitted) {
  const int64_t rows = 6000;
  std::vector<double> x(rows);
  std::vector<int64_t> y(rows);
  for (int64_t i = 0; i < rows; ++i) {
    x[i] = static_cast<double>(i);
    y[i] = i % 2;
  }
  const mlpackrkt_tree_options options = {
      rows, 1, MLPACKRKT_GINI, 2, 0, 1, 1, 0, 1, 0, rows, MLPACKRKT_BEST};
  mlpackrkt_call call = {1, {}};
  mlpackrkt_trees* grown = nullptr;
  int64_t nodes = 0;
  const int status = mlpackrkt_tree_classifier_fit(
      &call, &options, x.data(), y.data(), nullptr, &grown, &nodes);
  mlpackrkt_trees_free(grown);
  *static_cast<int64_t*>(fitted) = status == 0 ? nodes : -1;
  return nullptr;
}

TEST(TreeSplit, AChainOfSixThousandLevelsGrowsFromASmallStack) {
  pthread_attr_t attributes;
  pthread_attr_init(&attributes);
  pthread_attr_setstacksize(&attributes, 512 * 1024);
  pthread_t thread;
  int64_t nodes = 0;
  ASSERT_EQ(pthread_create(&thread, &attributes, chain, &nodes), 0);
  pthread_join(thread, nullptr);
  pthread_attr_destroy(&attributes);
  EXPECT_EQ(nodes, 2 * 6000 - 1);
}

}  // namespace
