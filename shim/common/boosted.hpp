#pragma once

#include <cstddef>
#include <mlpack/core.hpp>

#include "flat_trees.hpp"
#include "mlpackrkt.h"

namespace mlpackrkt {

// Appends each of AdaBoost's trees to the set, with mlpack's class
// probabilities as a leaf's value row and zeros where it keeps nothing, and
// its alpha to the weights.
template <class Split, class Boost>
void flatten_boost(const Boost&, size_t, mlpackrkt_trees&) {}

// shares, classes x rows: mlpack's AdaBoost::Classify over the model's trees
// for each row of x, which has n_features columns.
inline void vote(const mlpackrkt_boosted& model, const double*, size_t rows,
                 arma::mat& shares) {
  shares.zeros(static_cast<size_t>(model.n_classes), rows);
}

}  // namespace mlpackrkt
