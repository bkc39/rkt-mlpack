#include <algorithm>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <memory>
#include <mlpack/core.hpp>
#include <mlpack/methods/adaboost.hpp>
#include <mlpack/methods/decision_tree.hpp>
#include <string>
#include <type_traits>
#include <variant>
#include <vector>

#include "best_split.hpp"
#include "big_stack.hpp"
#include "checks.hpp"
#include "column_draw.hpp"
#include "guarded.hpp"
#include "mlpackrkt.h"

namespace {

template <class Fitness>
using learner =
    mlpack::DecisionTree<Fitness, mlpackrkt::best_split,
                         mlpack::AllCategoricalSplit, mlpackrkt::column_draw>;

using mlpackrkt::require;

template <class Tree>
size_t nodes_of(const Tree& root) {
  size_t count = 0;
  std::vector<const Tree*> pending{&root};
  while (!pending.empty()) {
    const Tree* node = pending.back();
    pending.pop_back();
    ++count;
    for (size_t c = 0; c < node->NumChildren(); ++c)
      pending.push_back(&node->Child(c));
  }
  return count;
}

template <class Boost>
int64_t bytes_of(const Boost& boost) {
  using Tree = std::decay_t<decltype(boost.WeakLearner(0))>;
  size_t bytes = 0;
  for (size_t i = 0; i < boost.WeakLearners(); ++i)
    bytes +=
        nodes_of(boost.WeakLearner(i)) * (sizeof(Tree) + 2 * sizeof(void*)) +
        sizeof(double);
  return static_cast<int64_t>(bytes);
}

template <class Boost>
void require_weights(const Boost& boost) {
  double total = 0;
  for (size_t i = 0; i < boost.WeakLearners(); ++i) {
    require(std::isfinite(boost.Alpha(i)), "the trees' weights are not finite");
    total += boost.Alpha(i);
  }
  require(total > 0, "no tree is better than chance");
}

}  // namespace

struct mlpackrkt_adaboost {
  std::variant<mlpack::AdaBoost<learner<mlpack::GiniGain>>,
               mlpack::AdaBoost<learner<mlpack::InformationGain>>>
      model;
  size_t cols, classes, stack;
};

int mlpackrkt_adaboost_fit(mlpackrkt_call* call,
                           const mlpackrkt_adaboost_options* options,
                           const double* x, const int64_t* y,
                           mlpackrkt_adaboost** fitted, int64_t* n_trees,
                           int64_t* bytes) {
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
    auto model = std::make_unique<mlpackrkt_adaboost>();
    model->cols = points.n_rows;
    model->classes = static_cast<size_t>(o.n_classes);
    model->stack =
        mlpackrkt::stack_for(o.max_depth, o.min_samples_leaf, points.n_cols);
    int64_t trees = 0, held = 0;
    mlpackrkt::on_stack(model->stack, [&] {
      try {
        mlpackrkt::seed_tree(mlpackrkt::this_tree().generator,
                             static_cast<uint64_t>(o.random_state), 0, 0);
        if (o.criterion == MLPACKRKT_ENTROPY)
          model->model.emplace<1>();
        std::visit(
            [&](auto& boost) {
              boost.Train(points, codes, model->classes,
                          static_cast<size_t>(o.n_estimators), 0.0,
                          static_cast<size_t>(o.min_samples_leaf), 0.0,
                          o.max_depth == 0
                              ? size_t{0}
                              : static_cast<size_t>(o.max_depth) + 1,
                          mlpackrkt::column_draw());
              require_weights(boost);
              trees = static_cast<int64_t>(boost.WeakLearners());
              held = static_cast<int64_t>(sizeof(mlpackrkt_adaboost)) +
                     bytes_of(boost);
            },
            model->model);
      } catch (...) {
        model.reset();
        throw;
      }
    });
    *n_trees = trees;
    *bytes = held;
    *fitted = model.release();
  });
}

int mlpackrkt_adaboost_weights(mlpackrkt_call* call,
                               const mlpackrkt_adaboost* fitted,
                               double* weights) {
  return mlpackrkt::guarded(call, [&] {
    std::visit(
        [&](const auto& boost) {
          for (size_t i = 0; i < boost.WeakLearners(); ++i)
            weights[i] = 2 * boost.Alpha(i);
        },
        fitted->model);
  });
}

int mlpackrkt_adaboost_predict(mlpackrkt_call* call,
                               const mlpackrkt_adaboost* fitted,
                               const double* x, int64_t rows, int64_t cols,
                               int64_t* labels, double* probabilities) {
  return mlpackrkt::guarded(call, [&] {
    require(static_cast<size_t>(cols) == fitted->cols,
            "X: expected " + std::to_string(fitted->cols) + " columns, got " +
                std::to_string(cols));
    const arma::mat& points =
        mlpackrkt::borrow_rows(x, static_cast<size_t>(rows),
                               static_cast<size_t>(cols))
            .points;
    mlpackrkt::require_finite(points, "X");
    arma::Row<size_t> predicted;
    arma::mat shares;
    mlpackrkt::on_stack(fitted->stack, [&] {
      std::visit(
          [&](const auto& boost) { boost.Classify(points, predicted, shares); },
          fitted->model);
    });
    const size_t k = fitted->classes;
    if (labels)
      for (size_t j = 0; j < predicted.n_elem; ++j)
        labels[j] = static_cast<int64_t>(predicted[j]);
    if (!probabilities)
      return;
    if (k == 1) {
      std::fill(probabilities, probabilities + predicted.n_elem, 1.0);
      return;
    }
    const double scale =
        static_cast<double>(k) / static_cast<double>((k - 1) * (k - 1));
    std::vector<double> z(k);
    for (size_t j = 0; j < predicted.n_elem; ++j) {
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

void mlpackrkt_adaboost_free(mlpackrkt_adaboost* fitted) {
  if (!fitted)
    return;
  try {
    mlpackrkt::on_stack(fitted->stack, [&] { delete fitted; });
  } catch (...) {
    delete fitted;
  }
}
