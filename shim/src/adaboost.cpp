#include <algorithm>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <memory>
#include <mlpack/core.hpp>
#include <mlpack/methods/adaboost.hpp>
#include <mlpack/methods/decision_tree.hpp>
#include <string>
#include <vector>

#include "best_split.hpp"
#include "big_stack.hpp"
#include "boosted.hpp"
#include "checks.hpp"
#include "column_draw.hpp"
#include "flat_trees.hpp"
#include "guarded.hpp"
#include "mlpackrkt.h"

namespace {

template <class Fitness>
using learner =
    mlpack::DecisionTree<Fitness, mlpackrkt::best_split,
                         mlpack::AllCategoricalSplit, mlpackrkt::column_draw>;

using mlpackrkt::require;

template <class Boost>
void require_weights(const Boost& boost) {
  double total = 0;
  for (size_t i = 0; i < boost.WeakLearners(); ++i) {
    require(std::isfinite(boost.Alpha(i)), "the trees' weights are not finite");
    total += boost.Alpha(i);
  }
  require(total > 0, "no tree is better than chance");
}

// Trains and flattens; the model, deep as its trees, is destroyed here too.
template <class Fitness>
void grow(const mlpackrkt_adaboost_options& o, const arma::mat& points,
          const arma::Row<size_t>& codes, mlpackrkt_trees& set) {
  const auto classes = static_cast<size_t>(o.n_classes);
  mlpack::AdaBoost<learner<Fitness>> boost;
  boost.Train(
      points, codes, classes, static_cast<size_t>(o.n_estimators), 0.0,
      static_cast<size_t>(o.min_samples_leaf), 0.0,
      o.max_depth == 0 ? size_t{0} : static_cast<size_t>(o.max_depth) + 1,
      mlpackrkt::column_draw());
  require_weights(boost);
  mlpackrkt::flatten_boost<mlpackrkt::best_split<Fitness>>(boost, classes, set);
}

}  // namespace

int mlpackrkt_adaboost_fit(mlpackrkt_call* call,
                           const mlpackrkt_adaboost_options* options,
                           const double* x, const int64_t* y,
                           mlpackrkt_trees** grown, int64_t* n_trees,
                           int64_t* n_nodes) {
  return mlpackrkt::guarded(call, [&] {
    const mlpackrkt_adaboost_options& o = *options;
    require(o.n_estimators >= 1, "n-estimators: expected at least 1");
    require(o.n_classes >= 1, "n-classes: expected at least 1");
    require(o.rows >= 1, "X: expected at least 1 row");
    const arma::mat& points =
        mlpackrkt::borrow_rows(x, static_cast<size_t>(o.rows),
                               static_cast<size_t>(o.cols))
            .points;
    mlpackrkt::require_finite(points, "X");
    arma::Row<size_t> codes(points.n_cols);
    for (size_t row = 0; row < codes.n_elem; ++row) {
      require(0 <= y[row] && y[row] < o.n_classes,
              "y: expected codes from 0 to " + std::to_string(o.n_classes - 1) +
                  ", got " + std::to_string(y[row]) + " at row " +
                  std::to_string(row));
      codes[row] = static_cast<size_t>(y[row]);
    }
    auto set = std::make_unique<mlpackrkt_trees>();
    mlpackrkt::on_stack(
        mlpackrkt::stack_for(o.max_depth, o.min_samples_leaf, points.n_cols),
        [&] {
          mlpackrkt::seed_tree(mlpackrkt::this_tree().generator,
                               static_cast<uint64_t>(o.random_state), 0, 0);
          if (o.criterion == MLPACKRKT_ENTROPY)
            grow<mlpack::InformationGain>(o, points, codes, *set);
          else
            grow<mlpack::GiniGain>(o, points, codes, *set);
        });
    *n_trees = static_cast<int64_t>(set->weights.size());
    *n_nodes = static_cast<int64_t>(set->feature.size());
    *grown = set.release();
  });
}

int mlpackrkt_adaboost_weights(mlpackrkt_call* call,
                               const mlpackrkt_trees* grown, double* weights) {
  return mlpackrkt::guarded(call, [&] {
    for (size_t i = 0; i < grown->weights.size(); ++i)
      weights[i] = 2 * grown->weights[i];
  });
}

int mlpackrkt_adaboost_predict(mlpackrkt_call* call,
                               const mlpackrkt_boosted* model, const double* x,
                               int64_t rows, int64_t cols, int64_t* labels,
                               double* probabilities) {
  return mlpackrkt::guarded(call, [&] {
    const mlpackrkt_boosted& m = *model;
    require(cols == m.n_features, "X: expected " +
                                      std::to_string(m.n_features) +
                                      " columns, got " + std::to_string(cols));
    const arma::mat& points =
        mlpackrkt::borrow_rows(x, static_cast<size_t>(rows),
                               static_cast<size_t>(cols))
            .points;
    mlpackrkt::require_finite(points, "X");
    const auto trees = static_cast<size_t>(std::max<int64_t>(m.n_trees, 1));
    // A row takes about as many steps as the bits of a tree's node count.
    const auto nodes =
        static_cast<uint64_t>(m.trees->starts[m.n_trees]) / trees + 1;
    const mlpackrkt::thread_count team(mlpackrkt::threads_for(
        points.n_cols * trees *
        static_cast<size_t>(64 - __builtin_clzll(nodes))));
    arma::mat shares;
    mlpackrkt::vote(m, x, points.n_cols, shares);
    const auto k = static_cast<size_t>(m.n_classes);
    if (labels)
      for (size_t j = 0; j < shares.n_cols; ++j)
        labels[j] = static_cast<int64_t>(shares.col(j).index_max());
    if (!probabilities)
      return;
    if (k == 1) {
      std::fill(probabilities, probabilities + shares.n_cols, 1.0);
      return;
    }
    const double scale =
        static_cast<double>(k) / static_cast<double>((k - 1) * (k - 1));
    std::vector<double> z(k);
    for (size_t j = 0; j < shares.n_cols; ++j) {
      double top = -HUGE_VAL;
      for (size_t c = 0; c < k; ++c) {
        z[c] = scale * shares(c, j);
        top = std::max(top, z[c]);
      }
      double sum = 0;
      for (size_t c = 0; c < k; ++c) {
        z[c] = std::exp(z[c] - top);
        sum += z[c];
      }
      for (size_t c = 0; c < k; ++c)
        probabilities[j * k + c] = z[c] / sum;
    }
  });
}
