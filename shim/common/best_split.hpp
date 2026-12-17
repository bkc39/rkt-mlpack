#pragma once

#include <algorithm>
#include <cfloat>
#include <cstddef>
#include <mlpack/core.hpp>
#include <numeric>
#include <tuple>

#include "column_draw.hpp"

namespace mlpackrkt {

// Halfway, but never at b, where a row of b would go left.
inline double threshold_between(double a, double b) {
  const double t = a / 2 + b / 2;
  return t == b ? a : t;
}

// mlpack's NumericSplitType for both trees (see plans/layout.md). The node's
// best split so far is in `aux`, which the tree derives from, so a column wins
// only by beating it; the gain returned is below 0, so every column is tried.
template <class Search, class Fitness>
struct split_rule {
  struct AuxiliarySplitInfo {
    double threshold = 0;
    double best = 0;
    bool found = false;
  };

  // At least `minimum` rows a side; the gain is the sides' weighted sum.
  template <class Data, class Weights, class Gain>
  static double scan(double parent, const Data& data, const Weights& weights,
                     size_t minimum, arma::vec& splitInfo,
                     AuxiliarySplitInfo& aux, Gain&& gain) {
    const size_t m = std::max<size_t>(minimum, 1);
    if ((!aux.found && -parent <= DBL_EPSILON) || m > data.n_elem / 2) {
      this_tree.varied = true;  // a leaf, whatever the columns
      return DBL_MAX;
    }
    double t = 0, scaled = 0;
    if (!Search::search(data, m, gain, t, scaled) ||
        (aux.found && !(scaled > aux.best)))
      return DBL_MAX;
    aux = {t, scaled, true};
    splitInfo.set_size(1);
    splitInfo[0] = t;
    return std::min(aux.best / arma::accu(weights), -DBL_MIN);
  }

  template <bool UseWeights, class Data, class Labels, class Weights>
  static double SplitIfBetter(double bestGain, const Data& data,
                              const Labels& labels, size_t numClasses,
                              const Weights& weights, size_t minimumLeafSize,
                              double, arma::vec& splitInfo,
                              AuxiliarySplitInfo& aux) {
    static_assert(UseWeights);
    struct {
      const Labels& labels;
      const Weights& weights;
      size_t k;
      arma::mat sums;
      double sides[2] = {0, 0};

      void move(size_t row, size_t side) {
        sums.at(labels[row], side) += weights[row];
        sides[side] += weights[row];
      }
      void start(const arma::uvec& order, size_t m) {
        sums.zeros(k, 2);
        for (size_t i = 0; i < order.n_elem; ++i)
          move(order[i], i + 1 < m ? 0 : 1);
      }
      void step(const arma::uvec& order, size_t i) {
        sums.at(labels[order[i]], 1) -= weights[order[i]];
        sides[1] -= weights[order[i]];
        move(order[i], 0);
      }
      double value() const {
        return sides[0] * Fitness::template EvaluatePtr<true>(sums.colptr(0), k,
                                                              sides[0]) +
               sides[1] * Fitness::template EvaluatePtr<true>(sums.colptr(1), k,
                                                              sides[1]);
      }
    } gain{labels, weights, numClasses, {}, {0, 0}};
    return scan(bestGain, data, weights, minimumLeafSize, splitInfo, aux, gain);
  }

  // The targets are centred on the node's weighted mean, since MSEGain takes
  // the difference of a mean square and a squared mean.
  template <bool UseWeights, class Data, class Responses, class Weights>
  static double SplitIfBetter(double bestGain, const Data& data,
                              const Responses& responses,
                              const Weights& weights, size_t minimumLeafSize,
                              double, arma::vec& splitInfo,
                              AuxiliarySplitInfo& aux, Fitness& fitness) {
    static_assert(UseWeights);
    if (responses.min() == responses.max()) {
      this_tree.varied = true;
      return DBL_MAX;
    }
    struct {
      const Responses& responses;
      const Weights& weights;
      Fitness& fitness;
      arma::rowvec y, w;
      double sides[2] = {0, 0};

      void start(const arma::uvec& order, size_t m) {
        const double mean =
            std::inner_product(weights.begin(), weights.end(),
                               responses.begin(), 0.0) /
            std::accumulate(weights.begin(), weights.end(), 0.0);
        y.set_size(order.n_elem);
        w.set_size(order.n_elem);
        for (size_t i = 0; i < order.n_elem; ++i) {
          y[i] = responses[order[i]] - mean;
          w[i] = weights[order[i]];
          sides[i + 1 < m ? 0 : 1] += w[i];
        }
        fitness.template BinaryScanInitialize<true>(y, w, m);
      }
      void step(const arma::uvec&, size_t i) {
        fitness.template BinaryStep<true>(y, w, i);
        sides[0] += w[i];
        sides[1] -= w[i];
      }
      double value() const {
        const auto [left, right] = fitness.BinaryGains();
        return sides[0] * left + sides[1] * right;
      }
    } gain{responses, weights, fitness, {}, {}, {0, 0}};
    return scan(bestGain, data, weights, minimumLeafSize, splitInfo, aux, gain);
  }

  static size_t NumChildren(const arma::vec& splitInfo,
                            const AuxiliarySplitInfo&) {
    return splitInfo.n_elem == 0 ? 0 : 2;
  }

  template <class Element>
  static size_t CalculateDirection(const Element& x, const arma::vec& splitInfo,
                                   const AuxiliarySplitInfo&) {
    return x <= splitInfo[0] ? 0 : 1;
  }
};

// Every place between two values leaving m rows a side; the first best wins.
struct sorted_scan {
  template <class Data, class Gain>
  static bool search(const Data& data, size_t m, Gain& gain, double& t,
                     double& best) {
    const size_t n = data.n_elem;
    const arma::rowvec column(data);
    if (column.min() == column.max())
      return false;
    this_tree.varied = true;
    const arma::uvec order = arma::stable_sort_index(column);
    bool found = false;
    gain.start(order, m);
    for (size_t index = m; index <= n - m; ++index) {
      gain.step(order, index - 1);
      const double a = column[order[index - 1]];
      const double b = column[order[index]];
      if (a == b)
        continue;
      const double scaled = gain.value();
      if (found && !(scaled > best))
        continue;
      t = threshold_between(a, b);
      best = scaled;
      found = true;
    }
    return found;
  }
};

// One threshold, uniform between the node's least and greatest value.
struct random_threshold {
  template <class Data, class Gain>
  static bool search(const Data& data, size_t m, Gain& gain, double& t,
                     double& scaled) {
    const size_t n = data.n_elem;
    const arma::rowvec values(data);
    const double lo = values.min(), hi = values.max();
    if (lo == hi)
      return false;
    this_tree.varied = true;
    const double u =
        static_cast<double>(this_tree.generator() >> 11) * 0x1.0p-53;
    t = u * hi + (1 - u) * lo;  // never overflows, unlike lo + u * (hi - lo)
    if (!(lo <= t && t < hi))
      t = lo;
    // Rows at most t first, the rest after them in reverse; no branch.
    static thread_local arma::uvec order;
    order.set_size(n);
    size_t left = 0, right = n - 1;
    for (size_t i = 0; i < n; ++i) {
      const bool goes_left = values[i] <= t;
      order[left] = i;
      order[right] = i;
      left += goes_left;
      right -= !goes_left;
    }
    if (left < m || n - left < m)
      return false;
    gain.start(order, left + 1);
    scaled = gain.value();
    return true;
  }
};

template <class Fitness>
using best_split = split_rule<sorted_scan, Fitness>;
template <class Fitness>
using random_split = split_rule<random_threshold, Fitness>;

}  // namespace mlpackrkt
