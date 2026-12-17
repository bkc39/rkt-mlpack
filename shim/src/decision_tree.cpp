#include <algorithm>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <memory>
#include <mlpack/core.hpp>
#include <mlpack/methods/decision_tree.hpp>
#include <numeric>

#include "best_split.hpp"
#include "big_stack.hpp"
#include "checks.hpp"
#include "column_draw.hpp"
#include "flat_trees.hpp"
#include "guarded.hpp"
#include "mlpackrkt.h"

namespace {

using mlpackrkt::best_split;
using mlpackrkt::borrow_rows;
using mlpackrkt::column_draw;
using mlpackrkt::require;
using mlpackrkt::require_finite;
using mlpackrkt::tally;
using mlpackrkt::this_tree;

template <class Fitness>
using classifier =
    mlpack::DecisionTree<Fitness, best_split, mlpack::AllCategoricalSplit,
                         column_draw>;
template <class Fitness>
using regressor =
    mlpack::DecisionTreeRegressor<Fitness, best_split,
                                  mlpack::AllCategoricalSplit, column_draw>;

// mlpack squares sums of weights and ignores a side of weight below 1e-9, so
// the fit sees the weights scaled by a power of two to a mean near 1.
struct fit {
  const mlpackrkt_tree_options& options;
  arma::mat points;  // the caller's rows, as mlpack's columns
  arma::rowvec weights;
  arma::uvec kept;  // the rows of weight above 0, which mlpack is given
  int exponent = 0;
  std::unique_ptr<mlpackrkt_trees> set = std::make_unique<mlpackrkt_trees>();

  fit(const mlpackrkt_tree_options& options, const double* x,
      const double* sample_weight)
      : options(options),
        points(borrow_rows(x, static_cast<size_t>(options.rows),
                           static_cast<size_t>(options.cols))
                   .points),
        weights(arma::ones<arma::rowvec>(points.n_cols)) {
    require_finite(points, "X");
    if (sample_weight) {
      weights = arma::rowvec(sample_weight, points.n_cols);
      require_finite(weights, "sample-weight");
      exponent = std::ilogb(arma::mean(weights));
      weights.transform([&](double w) { return std::ldexp(w, -exponent); });
    }
    kept = arma::find(weights > 0);
  }

  // mlpack's tree is built, copied out and destroyed on a stack of its own.
  template <class Tree, class Fitness, class Targets, class... Arguments>
  void grow(const Targets& targets, Arguments... arguments) {
    mlpackrkt::on_stack(mlpackrkt::stack_for(options, kept.n_elem), [&] {
      mlpackrkt::seed_tree(this_tree.generator,
                           static_cast<uint64_t>(options.random_state), 0, 0);
      const auto depth = static_cast<size_t>(options.max_depth);
      const Tree tree(arma::mat(points.cols(kept)), Targets(targets.cols(kept)),
                      arguments..., arma::rowvec(weights.cols(kept)),
                      static_cast<size_t>(options.min_samples_leaf), 0.0,
                      depth == 0 ? 0 : depth + 1,
                      column_draw(static_cast<size_t>(options.max_features)));
      mlpackrkt::flatten<best_split<Fitness>>(tree, *set);
    });
  }

  void finish(mlpackrkt_trees** grown, int64_t* n_nodes) {
    for (double& weight : set->weighted_n_node_samples)
      weight = std::ldexp(weight, exponent);
    *n_nodes = static_cast<int64_t>(set->feature.size());
    *grown = set.release();
  }
};

template <class Fitness>
void classify(fit& fitting, const arma::Row<size_t>& codes, size_t k) {
  fitting.grow<classifier<Fitness>, Fitness>(codes, k);
  mlpackrkt_trees& set = *fitting.set;
  set.width = static_cast<int64_t>(k);
  const arma::mat sums = tally(set, fitting.points, fitting.weights, k,
                               [&](size_t row, double weight, double* node) {
                                 node[codes[row]] += weight;
                               });
  for (size_t node = 0; node < sums.n_cols; ++node) {
    const double total = set.weighted_n_node_samples[node];
    for (size_t c = 0; c < k; ++c)
      set.value.push_back(sums(c, node) / total);
    set.impurity.push_back(std::max(0.0, -Fitness::template EvaluatePtr<true>(
                                             sums.colptr(node), k, total)));
  }
}

}  // namespace

int mlpackrkt_tree_classifier_fit(mlpackrkt_call* call,
                                  const mlpackrkt_tree_options* options,
                                  const double* x, const int64_t* y,
                                  const double* sample_weight,
                                  mlpackrkt_trees** grown, int64_t* n_nodes) {
  return mlpackrkt::guarded(call, [&] {
    fit fitting(*options, x, sample_weight);
    arma::Row<size_t> codes(fitting.points.n_cols);
    for (size_t row = 0; row < codes.n_elem; ++row)
      codes[row] = static_cast<size_t>(y[row]);
    const auto k = static_cast<size_t>(options->n_classes);
    if (options->criterion == MLPACKRKT_GINI)
      classify<mlpack::GiniGain>(fitting, codes, k);
    else
      classify<mlpack::InformationGain>(fitting, codes, k);
    fitting.finish(grown, n_nodes);
  });
}

int mlpackrkt_tree_regressor_fit(mlpackrkt_call* call,
                                 const mlpackrkt_tree_options* options,
                                 const double* x, const double* y,
                                 const double* sample_weight,
                                 mlpackrkt_trees** grown, int64_t* n_nodes) {
  return mlpackrkt::guarded(call, [&] {
    fit fitting(*options, x, sample_weight);
    const arma::rowvec targets(y, fitting.points.n_cols);
    require_finite(borrow_rows(y, targets.n_elem, 1).points, "y");
    const double widest = 2 * arma::abs(targets).max();
    // In row order, so that a row of weight 0 adds exactly nothing.
    const arma::rowvec& weights = fitting.weights;
    const double sum = std::accumulate(weights.begin(), weights.end(), 0.0);
    require(std::isfinite(widest * widest * sum),
            "y: the values are too large for their squares");
    fitting.grow<regressor<mlpack::MSEGain>, mlpack::MSEGain>(targets);
    mlpackrkt_trees& set = *fitting.set;
    set.width = 1;
    const double root = std::inner_product(weights.begin(), weights.end(),
                                           targets.begin(), 0.0) /
                        sum;
    const arma::mat sums = tally(set, fitting.points, weights, 3,
                                 [&](size_t row, double weight, double* node) {
                                   const double centred = targets[row] - root;
                                   node[0] += weight * targets[row];
                                   node[1] += weight * centred;
                                   node[2] += weight * centred * centred;
                                 });
    for (size_t node = 0; node < sums.n_cols; ++node) {
      const double total = set.weighted_n_node_samples[node];
      const double shift = sums(1, node) / total;
      set.value.push_back(sums(0, node) / total);
      set.impurity.push_back(
          std::max(0.0, sums(2, node) / total - shift * shift));
    }
    fitting.finish(grown, n_nodes);
  });
}
