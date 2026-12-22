#include "boosted.hpp"

#include <gtest/gtest.h>
#include <pthread.h>

#include <cstdint>
#include <cstring>
#include <mlpack/core.hpp>
#include <mlpack/methods/adaboost.hpp>
#include <mlpack/methods/decision_tree.hpp>
#include <random>
#include <utility>
#include <vector>

#include "best_split.hpp"
#include "big_stack.hpp"
#include "boosted_entries.hpp"
#include "column_draw.hpp"
#include "flat_trees.hpp"
#include "mlpackrkt.h"

namespace {

using boosted_entries::alternating;
using boosted_entries::line;
using mlpackrkt::best_split;

template <class Fitness>
using learner =
    mlpack::DecisionTree<Fitness, best_split, mlpack::AllCategoricalSplit,
                         mlpackrkt::column_draw>;
template <class Fitness>
using boost = mlpack::AdaBoost<learner<Fitness>>;

struct data {
  std::vector<double> x;
  std::vector<int64_t> y;
  size_t rows, cols;

  arma::mat points() const {
    return arma::mat(const_cast<double*>(x.data()), cols, rows, false, true);
  }
  arma::Row<size_t> codes() const {
    return arma::conv_to<arma::Row<size_t>>::from(arma::Row<int64_t>(y));
  }
};

data blobs(size_t rows, size_t cols, uint64_t seed) {
  std::mt19937_64 generator(seed);
  std::normal_distribution<double> normal(0, 1);
  data d{{}, {}, rows, cols};
  for (size_t r = 0; r < rows; ++r) {
    std::vector<double> v(cols);
    for (double& e : v)
      e = normal(generator);
    d.x.insert(d.x.end(), v.begin(), v.end());
    d.y.push_back(v[0] + (cols > 2 ? v[1] * v[2] : 0) > 0.2 ? 1 : 0);
  }
  return d;
}

data chain(size_t rows) {
  return {line(static_cast<int64_t>(rows)),
          alternating(static_cast<int64_t>(rows)), rows, 1};
}

data ties(size_t rows) {
  data d{{}, {}, rows, 2};
  for (size_t r = 0; r < rows; ++r) {
    d.x.push_back(static_cast<double>(r % 3));
    d.x.push_back(static_cast<double>(r % 2));
    d.y.push_back(static_cast<int64_t>((r / 2) % 2));
  }
  return d;
}

data one_class(size_t rows) {
  data d = chain(rows);
  d.y.assign(rows, 0);
  return d;
}

struct setting {
  size_t classes, rounds, depth;
  int64_t criterion = MLPACKRKT_GINI;
  uint64_t seed = 0;
};

// As mlpackrkt_adaboost_fit trains, on this thread.
template <class Fitness>
void train(boost<Fitness>& model, const data& d, const setting& s) {
  mlpackrkt::seed_tree(mlpackrkt::this_tree().generator, s.seed, 0, 0);
  model.Train(d.points(), d.codes(), s.classes, s.rounds, 0.0, 1, 0.0,
              s.depth == 0 ? 0 : s.depth + 1, mlpackrkt::column_draw());
}

// Trains, then calls check(model) with mlpack's model, all on a stack deep
// enough for the trees.
template <class Check>
void with_trained(const data& d, const setting& s, Check&& check) {
  mlpackrkt::on_stack(
      mlpackrkt::stack_for(static_cast<int64_t>(s.depth), 1, d.rows), [&] {
        if (s.criterion == MLPACKRKT_ENTROPY) {
          boost<mlpack::InformationGain> model;
          train(model, d, s);
          check(model, best_split<mlpack::InformationGain>());
        } else {
          boost<mlpack::GiniGain> model;
          train(model, d, s);
          check(model, best_split<mlpack::GiniGain>());
        }
      });
}

// Walks mlpack's tree from the root and the arrays from `root`, expecting
// each node at the next index in pre-order with what mlpack holds for it, and
// zeros where AdaBoost keeps nothing.
template <class Tree, class Split>
void expect_flat(const Tree& tree, const Split&, const mlpackrkt_tree_arrays& a,
                 size_t root, size_t end, size_t classes) {
  std::vector<std::pair<const Tree*, size_t>> pending{{&tree, 0}};
  size_t next = 0;
  while (!pending.empty()) {
    const auto [node, at] = pending.back();
    pending.pop_back();
    ASSERT_EQ(at, next);
    ASSERT_LT(root + at, end);
    const size_t i = root + at;
    ++next;
    EXPECT_EQ(a.n_node_samples[i], 0);
    EXPECT_EQ(a.weighted_n_node_samples[i], 0.0);
    EXPECT_EQ(a.impurity[i], 0.0);
    if (node->NumChildren() == 0) {
      EXPECT_EQ(a.feature[i], -2);
      EXPECT_EQ(a.threshold[i], -2.0);
      EXPECT_EQ(a.left[i], -1);
      EXPECT_EQ(a.right[i], -1);
      for (size_t c = 0; c < classes; ++c)
        EXPECT_EQ(a.value[i * classes + c], node->ClassProbabilities()[c]);
      continue;
    }
    const auto& split =
        static_cast<const typename Split::AuxiliarySplitInfo&>(*node);
    EXPECT_EQ(a.feature[i], static_cast<int64_t>(node->SplitDimension()));
    EXPECT_EQ(a.threshold[i], split.threshold);
    EXPECT_EQ(a.left[i], static_cast<int64_t>(at) + 1);
    for (size_t c = 0; c < classes; ++c)
      EXPECT_EQ(a.value[i * classes + c], 0.0);
    pending.emplace_back(&node->Child(1), static_cast<size_t>(a.right[i]));
    pending.emplace_back(&node->Child(0), at + 1);
  }
  EXPECT_EQ(root + next, end);
}

template <class Model, class Split>
void expect_set(const Model& model, const Split& split,
                const mlpackrkt_tree_arrays& a, size_t trees, size_t classes) {
  ASSERT_EQ(trees, model.WeakLearners());
  for (size_t t = 0; t < trees; ++t)
    expect_flat(model.WeakLearner(t), split, a,
                static_cast<size_t>(a.starts[t]),
                static_cast<size_t>(a.starts[t + 1]), classes);
}

// mlpack's labels and shares against the vote over the flattened trees.
void expect_mlpacks_vote(const data& d, const data& q, const setting& s) {
  with_trained(d, s, [&](const auto& model, const auto& split) {
    arma::Row<size_t> theirs;
    arma::mat their_shares;
    model.Classify(q.points(), theirs, their_shares);
    mlpackrkt_trees set{};
    mlpackrkt::flatten_boost<std::decay_t<decltype(split)>>(model, s.classes,
                                                            set);
    ASSERT_EQ(set.weights.size(), model.WeakLearners());
    std::vector<double> doubled;
    for (const double alpha : set.weights)
      doubled.push_back(2 * alpha);
    const mlpackrkt_tree_arrays arrays = set.arrays();
    const mlpackrkt_boosted flat = {
        &arrays, doubled.data(), static_cast<int64_t>(doubled.size()),
        static_cast<int64_t>(s.classes), static_cast<int64_t>(d.cols)};
    arma::mat ours;
    mlpackrkt::vote(flat, q.x.data(), q.rows, ours);
    ASSERT_EQ(ours.n_rows, their_shares.n_rows);
    ASSERT_EQ(ours.n_cols, their_shares.n_cols);
    EXPECT_EQ(std::memcmp(ours.memptr(), their_shares.memptr(),
                          sizeof(double) * ours.n_elem),
              0);
    for (size_t j = 0; j < q.rows; ++j)
      EXPECT_EQ(ours.col(j).index_max(), theirs[j]) << j;
  });
}

const data kBlobs = blobs(256, 4, 1), kQueries = blobs(1000, 4, 6);

TEST(Boosted, TheVoteIsMlpacksClassifyBitForBit) {
  expect_mlpacks_vote(kBlobs, kQueries, {2, 50, 1});
  expect_mlpacks_vote(kBlobs, kQueries, {2, 50, 1, MLPACKRKT_ENTROPY});
  expect_mlpacks_vote(kBlobs, kQueries, {2, 20, 3});
  expect_mlpacks_vote(chain(3000), chain(3000), {2, 2, 0});
  expect_mlpacks_vote(ties(64), ties(30), {2, 30, 2});
  expect_mlpacks_vote(one_class(4), one_class(4), {1, 5, 1});
  expect_mlpacks_vote(blobs(500, 7, 3), blobs(2000, 7, 9),
                      {2, 100, 4, MLPACKRKT_ENTROPY});
}

TEST(Boosted, LeavesHoldMlpacksMajorityClassAndInnerNodesItsSplit) {
  for (const setting& s :
       {setting{2, 20, 3}, setting{2, 30, 4, MLPACKRKT_ENTROPY}}) {
    with_trained(kBlobs, s, [&](const auto& model, const auto& split) {
      using Split = std::decay_t<decltype(split)>;
      mlpackrkt_trees set{};
      mlpackrkt::flatten_boost<Split>(model, 2, set);
      ASSERT_EQ(set.starts.size(), model.WeakLearners() + 1);
      const arma::vec anywhere(4, arma::fill::zeros);
      for (size_t t = 0; t < model.WeakLearners(); ++t) {
        using Tree = std::decay_t<decltype(model.WeakLearner(t))>;
        std::vector<const Tree*> pending{&model.WeakLearner(t)};
        auto i = static_cast<size_t>(set.starts[t]);
        for (; !pending.empty(); ++i) {
          const Tree* node = pending.back();
          pending.pop_back();
          ASSERT_LT(i, set.feature.size());
          if (node->NumChildren() == 0) {
            const arma::rowvec row(&set.value[2 * i], 2, false, true);
            EXPECT_EQ(row.index_max(), node->Classify(anywhere));
            continue;
          }
          EXPECT_EQ(set.threshold[i], node->ClassProbabilities()[0]);
          pending.push_back(&node->Child(1));
          pending.push_back(&node->Child(0));
        }
      }
    });
  }
}

TEST(Boosted, TheArraysAreInPreOrderWithZerosWhereAdaBoostKeepsNothing) {
  for (const setting& s : {setting{2, 20, 3}, setting{2, 2, 0},
                           setting{1, 5, 1}, setting{2, 50, 1}}) {
    const data d = s.classes == 1 ? one_class(6)
                   : s.depth == 0 ? chain(200)
                                  : kBlobs;
    with_trained(d, s, [&](const auto& model, const auto& split) {
      mlpackrkt_trees set{};
      mlpackrkt::flatten_boost<std::decay_t<decltype(split)>>(model, s.classes,
                                                              set);
      EXPECT_EQ(set.width, static_cast<int64_t>(s.classes));
      ASSERT_EQ(set.starts.size(), model.WeakLearners() + 1);
      EXPECT_EQ(set.starts.front(), 0);
      const size_t nodes = set.feature.size();
      for (const size_t size :
           {set.left.size(), set.right.size(), set.n_node_samples.size(),
            set.threshold.size(), set.weighted_n_node_samples.size(),
            set.impurity.size()})
        ASSERT_EQ(size, nodes);
      ASSERT_EQ(set.value.size(), nodes * s.classes);
      EXPECT_EQ(set.starts.back(), static_cast<int64_t>(nodes));
      expect_set(model, split, set.arrays(), model.WeakLearners(), s.classes);
      ASSERT_EQ(set.weights.size(), model.WeakLearners());
      for (size_t t = 0; t < model.WeakLearners(); ++t)
        EXPECT_EQ(set.weights[t], model.Alpha(t));
    });
  }
}

TEST(Boosted, TheEntrysTreesAndWeightsAreMlpacksTrainedAlike) {
  const data d = blobs(300, 3, 4);
  for (const setting& s :
       {setting{2, 10, 2, MLPACKRKT_GINI, 5},
        setting{2, 10, 3, MLPACKRKT_ENTROPY, 0}, setting{2, 3, 0}}) {
    mlpackrkt_adaboost_options o = boosted_entries::options(
        static_cast<int64_t>(d.rows), static_cast<int64_t>(d.cols),
        static_cast<int64_t>(s.rounds), static_cast<int64_t>(s.depth));
    o.criterion = s.criterion;
    o.random_state = static_cast<int64_t>(s.seed);
    const boosted_entries::boosted fitted = boosted_entries::fit(o, d.x, d.y);
    ASSERT_EQ(fitted.status, 0) << fitted.message;
    with_trained(d, s, [&](const auto& model, const auto& split) {
      ASSERT_EQ(fitted.n_trees, static_cast<int64_t>(model.WeakLearners()));
      EXPECT_EQ(fitted.n_nodes, fitted.starts.back());
      expect_set(model, split, fitted.arrays(), model.WeakLearners(), 2);
      for (size_t t = 0; t < model.WeakLearners(); ++t)
        EXPECT_EQ(fitted.weights[t], 2 * model.Alpha(t));
    });
  }
}

TEST(Boosted, TheNodeCountCountsEveryNode) {
  const boosted_entries::boosted six = boosted_entries::fit(
      boosted_entries::options(6, 1, 2), line(6), {0, 0, 0, 1, 1, 0});
  ASSERT_EQ(six.status, 0) << six.message;
  EXPECT_EQ(six.n_nodes, 6);
  const boosted_entries::boosted deep = boosted_entries::fit(
      boosted_entries::options(1000, 1, 1, 0), line(1000), alternating(1000));
  ASSERT_EQ(deep.status, 0) << deep.message;
  EXPECT_EQ(deep.n_trees, 1);
  EXPECT_EQ(deep.n_nodes, 1999);
}

TEST(Boosted, ADeepChainFitsPredictsAndFreesFromA512KibThread) {
  struct outcome {
    boosted_entries::boosted fitted;
    boosted_entries::predicted out;
  } result;
  const auto run = [](void* argument) -> void* {
    auto& r = *static_cast<outcome*>(argument);
    r.fitted = boosted_entries::fit(boosted_entries::options(3000, 1, 2, 0),
                                    line(3000), alternating(3000));
    if (r.fitted.status == 0)
      r.out = boosted_entries::predict(r.fitted, line(3000), 1);
    return nullptr;
  };
  pthread_attr_t attributes;
  pthread_t thread;
  ASSERT_EQ(pthread_attr_init(&attributes), 0);
  ASSERT_EQ(pthread_attr_setstacksize(&attributes, 512 * 1024), 0);
  ASSERT_EQ(pthread_create(&thread, &attributes, run, &result), 0);
  pthread_attr_destroy(&attributes);
  pthread_join(thread, nullptr);
  ASSERT_EQ(result.fitted.status, 0) << result.fitted.message;
  ASSERT_EQ(result.out.status, 0) << result.out.message;
  EXPECT_EQ(result.out.labels, alternating(3000));
}

}  // namespace
