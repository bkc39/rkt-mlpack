#pragma once

#include <gtest/gtest.h>

#include <algorithm>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <limits>
#include <mlpack/core.hpp>
#include <random>
#include <string>
#include <vector>

#include "mlpackrkt.h"

namespace hmm_entries {

using values = std::vector<double>;
using codes = std::vector<int64_t>;

constexpr double kInfinity = std::numeric_limits<double>::infinity();

// tolerance is a share of the largest value wanted.
template <class Got>
void expect_near(const Got& got, const values& want, double tolerance) {
  ASSERT_EQ(got.size(), want.size());
  double largest = 0;
  for (const double w : want)
    largest = std::max(largest, std::abs(w));
  for (size_t i = 0; i < want.size(); ++i)
    EXPECT_NEAR(got[i], want[i], tolerance * largest) << i;
}

struct model {
  int64_t emission, n_features;
  values startprob, transmat, means, covariances, emissionprob;
  values weights = {};

  int64_t states() const {
    return static_cast<int64_t>(startprob.size());
  }

  int64_t components() const {
    return weights.empty() ? 1
                           : static_cast<int64_t>(weights.size()) / states();
  }

  mlpackrkt_hmm borrowed() {
    return {startprob.data(),
            transmat.data(),
            weights.empty() ? nullptr : weights.data(),
            means.data(),
            covariances.data(),
            emissionprob.data(),
            emission,
            states(),
            components(),
            n_features};
  }

  std::vector<values> arrays() const {
    return {startprob, transmat, means, covariances, emissionprob, weights};
  }
};

inline const model kSymbols = {MLPACKRKT_HMM_CATEGORICAL,
                               4,
                               {0.5, 0.3, 0.2},
                               {0.8, 0.1, 0.1, 0.25, 0.5, 0.25, 0.2, 0.2, 0.6},
                               {},
                               {},
                               {0.7, 0.1, 0.1, 0.1, 0.1, 0.4, 0.4, 0.1,  //
                                0.25, 0.125, 0.125, 0.5}};
inline const model kOneState = {MLPACKRKT_HMM_CATEGORICAL, 4, {1}, {1}, {}, {},
                                {0.4, 0.3, 0.2, 0.1}};
inline const model kFull = {MLPACKRKT_HMM_FULL,
                            2,
                            {0.75, 0.25},
                            {0.75, 0.25, 0.5, 0.5},
                            {0, 0, 2, 1},
                            {1, 0.5, 0.5, 2, 2, -0.5, -0.5, 1},
                            {}};
inline const model kDiagonal = {MLPACKRKT_HMM_DIAGONAL,
                                2,
                                {0.75, 0.25},
                                {0.75, 0.25, 0.5, 0.5},
                                {0, 0, 2, 1},
                                {1, 2, 0.5, 1},
                                {}};
inline const model kMixtures = {MLPACKRKT_HMM_FULL,
                                2,
                                {0.75, 0.25},
                                {0.75, 0.25, 0.5, 0.5},
                                {0, 0, 0, 1, 2, 1, 3, 3},
                                {1, 0.5, 0.5, 2, 1, 0, 0, 1,  //
                                 2, -0.5, -0.5, 1, 1, 0, 0, 2},
                                {},
                                {0.5, 0.5, 0.25, 0.75}};
inline const model kDiagonalMixtures = {MLPACKRKT_HMM_DIAGONAL,
                                        2,
                                        {0.75, 0.25},
                                        {0.75, 0.25, 0.5, 0.5},
                                        {0, 0, 0, 1, 2, 1, 3, 3},
                                        {1, 2, 0.5, 1, 1, 1, 2, 1},
                                        {},
                                        {0.5, 0.5, 0.25, 0.75}};

struct data {
  values rows;
  codes symbols, lengths;

  int64_t count(int64_t n_features) const {
    return static_cast<int64_t>(symbols.empty() ? rows.size()
                                                : symbols.size()) /
           (symbols.empty() ? n_features : 1);
  }

  mlpackrkt_sequences borrowed(int64_t n_features) const {
    return {rows.empty() ? nullptr : rows.data(),
            symbols.empty() ? nullptr : symbols.data(),
            lengths.data(),
            count(n_features),
            n_features,
            static_cast<int64_t>(lengths.size())};
  }

  std::vector<arma::mat> sequences(size_t n_features) const {
    const arma::mat all =
        symbols.empty()
            ? arma::mat(rows.data(), n_features, rows.size() / n_features)
            : arma::mat(arma::conv_to<arma::rowvec>::from(symbols));
    std::vector<arma::mat> each;
    size_t first = 0;
    for (const int64_t length : lengths) {
      const size_t next = first + static_cast<size_t>(length);
      each.push_back(all.cols(first, next - 1));
      first = next;
    }
    return each;
  }
};

inline data draw_symbols(const codes& lengths) {
  std::mt19937 generator(1);
  data x;
  x.lengths = lengths;
  for (const int64_t length : lengths)
    for (int64_t row = 0; row < length; ++row)
      x.symbols.push_back(
          static_cast<int64_t>(generator() % (row / 7 % 2 ? 4 : 2)));
  return x;
}

inline data draw_rows(const codes& lengths) {
  std::mt19937 generator(1);
  std::normal_distribution<> normal;
  data x;
  x.lengths = lengths;
  for (const int64_t length : lengths)
    for (int64_t row = 0; row < 2 * length; ++row)
      x.rows.push_back(normal(generator) + (row / 14 % 2 ? 0.0 : 2.0));
  return x;
}

inline data draw(const model& m, const codes& lengths) {
  return m.emission == MLPACKRKT_HMM_CATEGORICAL ? draw_symbols(lengths)
                                                 : draw_rows(lengths);
}

inline const codes kOneSequence = {200}, kSequences = {60, 1, 100, 2, 37};

struct fitted {
  int status = -1;
  std::string message;
  model found;
  double log_likelihood = 0;
  int64_t n_iter = -1, converged = -1;
};

inline mlpackrkt_hmm_options steps(int64_t n_iter, double tol = 0) {
  return {n_iter, 0, 1, tol, 0};
}

inline fitted fit(const model& from, const data& x,
                  mlpackrkt_hmm_options options,
                  const int64_t* states = nullptr) {
  fitted out;
  out.found = from;
  const mlpackrkt_hmm borrowed = out.found.borrowed();
  const mlpackrkt_sequences given = x.borrowed(from.n_features);
  mlpackrkt_call call = {4, {}};
  out.status =
      mlpackrkt_hmm_fit(&call, &options, &given, states, &borrowed,
                        &out.log_likelihood, &out.n_iter, &out.converged);
  out.message = call.message;
  return out;
}

struct predicted {
  int status = -1;
  std::string message;
  codes states;
  values probabilities;
  double path = 1, score = 1;
};

inline predicted predict(model m, const data& x, bool states = true,
                         bool path = true, bool probabilities = true,
                         bool score = true) {
  const mlpackrkt_hmm borrowed = m.borrowed();
  const mlpackrkt_sequences given = x.borrowed(m.n_features);
  const auto rows = static_cast<size_t>(given.n_rows);
  predicted out;
  out.states.assign(states ? rows : 0, -1);
  out.probabilities.assign(probabilities ? rows * m.startprob.size() : 0, -1);
  mlpackrkt_call call = {4, {}};
  out.status = mlpackrkt_hmm_predict(
      &call, &borrowed, &given, states ? out.states.data() : nullptr,
      path ? &out.path : nullptr,
      probabilities ? out.probabilities.data() : nullptr,
      score ? &out.score : nullptr);
  out.message = call.message;
  return out;
}

inline std::string refusal(const model& m, const data& x,
                           const mlpackrkt_hmm_options& options,
                           const int64_t* states = nullptr) {
  testing::internal::CaptureStderr();
  const fitted got = fit(m, x, options, states);
  EXPECT_EQ(testing::internal::GetCapturedStderr(), "");
  EXPECT_NE(got.status, 0);
  return got.message;
}

}  // namespace hmm_entries
