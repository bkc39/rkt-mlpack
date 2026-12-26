#include <algorithm>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <memory>
#include <mlpack/core.hpp>
#include <mlpack/methods/decision_tree.hpp>
#include <numeric>
#include <random>
#include <vector>

#include "best_split.hpp"
#include "big_stack.hpp"
#include "blocks.hpp"
#include "checks.hpp"
#include "column_draw.hpp"
#include "flat_trees.hpp"
#include "guarded.hpp"
#include "mlpackrkt.h"

namespace {

using mlpackrkt::best_split;
using mlpackrkt::borrow_rows;
using mlpackrkt::column_draw;
using mlpackrkt::random_split;
using mlpackrkt::require;
using mlpackrkt::require_finite;
using mlpackrkt::tally;
using mlpackrkt::this_tree;
using grown_tree = std::unique_ptr<mlpackrkt_trees>;

template <class Fitness, template <class> class Split>
using classifier =
    mlpack::DecisionTree<Fitness, Split, mlpack::AllCategoricalSplit,
                         column_draw>;
template <class Fitness, template <class> class Split>
using regressor =
    mlpack::DecisionTreeRegressor<Fitness, Split, mlpack::AllCategoricalSplit,
                                  column_draw>;

arma::rowvec scaled(arma::rowvec weights, int exponent) {
  weights.transform([&](double w) { return std::ldexp(w, exponent); });
  return weights;
}

// Of weights of at least 0, not all 0. Where the mean itself rounds to 0, it is
// taken of the weights scaled to a largest near 1.
int mean_exponent(const arma::rowvec& weights) {
  const double mean = arma::mean(weights);
  if (mean > 0)
    return std::ilogb(mean);
  const int largest = std::ilogb(weights.max());
  return largest + std::ilogb(arma::mean(scaled(weights, -largest)));
}

// mlpack squares sums of weights and ignores a side of weight below 1e-9, so
// the fit sees the weights scaled by a power of two to a mean near 1, once for
// every tree.
struct fit {
  const mlpackrkt_tree_options& options;
  arma::mat points;  // the caller's rows, as mlpack's columns
  arma::rowvec weights;
  int exponent = 0;
  grown_tree set = std::make_unique<mlpackrkt_trees>();

  fit(const mlpackrkt_tree_options& options, const double* x,
      const double* sample_weight)
      : options(options),
        points(borrow_rows(x, static_cast<size_t>(options.rows),
                           static_cast<size_t>(options.cols))
                   .points),
        weights(arma::ones<arma::rowvec>(points.n_cols)) {
    require(options.rows >= 1, "X: expected at least 1 row");
    require_finite(points, "X");
    if (sample_weight) {
      weights = arma::rowvec(sample_weight, points.n_cols);
      require_finite(weights, "sample-weight");
      require(weights.min() >= 0 && weights.max() > 0,
              "sample-weight: expected values of at least 0, not all 0");
      exponent = mean_exponent(weights);
      weights = scaled(weights, -exponent);
    }
  }

  arma::rowvec weights_of(size_t tree) const {
    if (!options.bootstrap)
      return weights;
    std::mt19937_64 generator;
    mlpackrkt::seed_tree(generator, static_cast<uint64_t>(options.random_state),
                         static_cast<uint32_t>(tree), 1);
    const auto draw = [&](const arma::uvec& rows) {
      arma::rowvec counts(points.n_cols, arma::fill::zeros);
      for (int64_t i = 0; i < options.max_samples; ++i)
        counts[rows[mlpackrkt::below(generator, rows.n_elem)]] += 1;
      return arma::rowvec(counts % weights);
    };
    const arma::rowvec drawn =
        draw(arma::regspace<arma::uvec>(0, points.n_cols - 1));
    return arma::any(drawn > 0) ? drawn : draw(arma::find(weights > 0));
  }

  template <class Tree, class Split, class Targets, class... Arguments>
  grown_tree grow(size_t t, const arma::rowvec& w, const Targets& targets,
                  Arguments... arguments) const {
    const arma::uvec kept = arma::find(w > 0);
    grown_tree tree = std::make_unique<mlpackrkt_trees>();
    mlpackrkt::on_stack(mlpackrkt::stack_for(options, kept.n_elem), [&] {
      mlpackrkt::seed_tree(this_tree().generator,
                           static_cast<uint64_t>(options.random_state),
                           static_cast<uint32_t>(t), 0);
      const auto depth = static_cast<size_t>(options.max_depth);
      const Tree grown(arma::mat(points.cols(kept)),
                       Targets(targets.cols(kept)), arguments...,
                       arma::rowvec(w.cols(kept)),
                       static_cast<size_t>(options.min_samples_leaf), 0.0,
                       depth == 0 ? 0 : depth + 1,
                       column_draw(static_cast<size_t>(options.max_features)));
      mlpackrkt::flatten<Split>(grown, *tree);
    });
    return tree;
  }

  template <class Grow>
  void forest(Grow&& grow_one) {
    const auto n = static_cast<size_t>(options.n_estimators);
    std::vector<grown_tree> trees(n);
    // Threads pay from about 10^5 values of X over all the trees.
    const mlpackrkt::thread_count team(std::min(
        mlpackrkt::threads_for(10 * points.n_elem * n), static_cast<int>(n)));
    mlpackrkt::for_blocks(
        n, 1, [&](size_t t, size_t) { trees[t] = grow_one(t, weights_of(t)); });
    for (const grown_tree& tree : trees)
      mlpackrkt::append(*set, *tree);
  }

  void finish(mlpackrkt_trees** grown, int64_t* n_nodes) {
    for (double& weight : set->weighted_n_node_samples)
      weight = std::ldexp(weight, exponent);
    *n_nodes = static_cast<int64_t>(set->feature.size());
    *grown = set.release();
  }
};

template <class Fitness, template <class> class Split>
void classify(fit& fitting, const arma::Row<size_t>& codes, size_t k) {
  fitting.forest([&](size_t t, const arma::rowvec& weights) {
    grown_tree tree = fitting.grow<classifier<Fitness, Split>, Split<Fitness>>(
        t, weights, codes, k);
    tree->width = static_cast<int64_t>(k);
    const arma::mat sums = tally(*tree, fitting.points, weights, k,
                                 [&](size_t row, double weight, double* node) {
                                   node[codes[row]] += weight;
                                 });
    for (size_t node = 0; node < sums.n_cols; ++node) {
      const double total = tree->weighted_n_node_samples[node];
      for (size_t c = 0; c < k; ++c)
        tree->value.push_back(sums(c, node) / total);
      tree->impurity.push_back(std::max(
          0.0,
          -Fitness::template EvaluatePtr<true>(sums.colptr(node), k, total)));
    }
    return tree;
  });
}

template <template <class> class Split>
void regress(fit& fitting, const arma::rowvec& targets) {
  fitting.forest([&](size_t t, const arma::rowvec& weights) {
    grown_tree tree =
        fitting.grow<regressor<mlpack::MSEGain, Split>, Split<mlpack::MSEGain>>(
            t, weights, targets);
    tree->width = 1;
    // In row order, so that a row of weight 0 adds exactly nothing.
    const double root = std::inner_product(weights.begin(), weights.end(),
                                           targets.begin(), 0.0) /
                        std::accumulate(weights.begin(), weights.end(), 0.0);
    const arma::mat sums = tally(*tree, fitting.points, weights, 3,
                                 [&](size_t row, double weight, double* node) {
                                   const double centred = targets[row] - root;
                                   node[0] += weight * targets[row];
                                   node[1] += weight * centred;
                                   node[2] += weight * centred * centred;
                                 });
    for (size_t node = 0; node < sums.n_cols; ++node) {
      const double total = tree->weighted_n_node_samples[node];
      const double shift = sums(1, node) / total;
      tree->value.push_back(sums(0, node) / total);
      tree->impurity.push_back(
          std::max(0.0, sums(2, node) / total - shift * shift));
    }
    return tree;
  });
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
    const bool gini = options->criterion == MLPACKRKT_GINI;
    if (options->splitter == MLPACKRKT_RANDOM && gini)
      classify<mlpack::GiniGain, random_split>(fitting, codes, k);
    else if (options->splitter == MLPACKRKT_RANDOM)
      classify<mlpack::InformationGain, random_split>(fitting, codes, k);
    else if (gini)
      classify<mlpack::GiniGain, best_split>(fitting, codes, k);
    else
      classify<mlpack::InformationGain, best_split>(fitting, codes, k);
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
    const arma::rowvec& weights = fitting.weights;
    const double heaviest_tree =
        options->bootstrap
            ? static_cast<double>(options->max_samples) * weights.max()
            : std::accumulate(weights.begin(), weights.end(), 0.0);
    require(std::isfinite(widest * widest * heaviest_tree),
            "y: the values are too large for their squares");
    if (options->splitter == MLPACKRKT_RANDOM)
      regress<random_split>(fitting, targets);
    else
      regress<best_split>(fitting, targets);
    fitting.finish(grown, n_nodes);
  });
}
