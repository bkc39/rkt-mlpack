#include <gtest/gtest.h>

#include <algorithm>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <string>
#include <vector>

#include "hmm_entries.hpp"
#include "mlpackrkt.h"

using namespace hmm_entries;

namespace {

const std::vector<model> kBoth = {kMixtures, kDiagonalMixtures};

void expect_near(const values& got, const values& want, double tolerance) {
  ASSERT_EQ(got.size(), want.size());
  for (size_t i = 0; i < want.size(); ++i)
    EXPECT_NEAR(got[i], want[i], tolerance) << i;
}

mlpackrkt_hmm_options from_rows(int64_t n_iter, double reg_covar = 1e-6) {
  return {n_iter, 0, 0, 0, reg_covar};
}

model blank(int64_t emission, size_t states, size_t components, size_t cols) {
  const size_t cells = emission == MLPACKRKT_HMM_FULL ? cols * cols : cols;
  return {emission,
          static_cast<int64_t>(cols),
          values(states),
          values(states * states),
          values(states * components * cols),
          values(states * components * cells),
          {},
          values(states * components)};
}

TEST(HmmMixture, OfOneComponentIsTheSingleGaussian) {
  for (const model& single : {kFull, kDiagonal}) {
    model mixture = single;
    mixture.weights = {1, 1};
    const data x = draw(single, kSequences);
    for (const int64_t n : {0, 1, 10}) {
      const fitted want = fit(single, x, steps(n));
      const fitted got = fit(mixture, x, steps(n));
      ASSERT_EQ(got.status, 0) << got.message;
      EXPECT_EQ(got.found.weights, mixture.weights);
      expect_near(got.found.startprob, want.found.startprob, 1e-12);
      expect_near(got.found.transmat, want.found.transmat, 1e-12);
      expect_near(got.found.means, want.found.means, 1e-12);
      expect_near(got.found.covariances, want.found.covariances, 1e-12);
      EXPECT_NEAR(got.log_likelihood, want.log_likelihood, 1e-9);
      EXPECT_EQ(got.n_iter, n);
    }
  }
}

TEST(HmmMixture, GoesOnFromTheMixtureItHas) {
  for (const model& from : kBoth) {
    const data x = draw(from, kSequences);
    double before = fit(from, x, steps(0)).log_likelihood;
    for (int64_t n = 1; n <= 30; ++n) {
      const double after = fit(from, x, steps(n)).log_likelihood;
      EXPECT_GE(after, before - 1e-9) << n;
      before = after;
    }
    const fitted half = fit(from, x, steps(15));
    const fitted whole = fit(half.found, x, steps(15));
    EXPECT_NEAR(whole.log_likelihood, before, 1e-9);
  }
}

TEST(HmmMixture, AStateThatNoRowIsInKeepsItsOwn) {
  for (model from : kBoth) {
    from.startprob = {1, 0};
    from.transmat = {1, 0, 0.5, 0.5};
    const auto second = [](const values& all) {
      return values(all.begin() + static_cast<ptrdiff_t>(all.size() / 2),
                    all.end());
    };
    const fitted got = fit(from, draw(from, {50}), steps(5));
    ASSERT_EQ(got.status, 0) << got.message;
    EXPECT_EQ(second(got.found.weights), second(from.weights));
    EXPECT_EQ(second(got.found.means), second(from.means));
    EXPECT_EQ(second(got.found.covariances), second(from.covariances));
  }
}

TEST(HmmMixture, WeightsAddUpTo1WhateverTheDensitiesAre) {
  for (const double centre : {10.0, 1e3, 1e6}) {
    for (const double variance : {1.0, 1e-3, 1e-6}) {
      const model from = {MLPACKRKT_HMM_DIAGONAL,
                          1,
                          {0.5, 0.5},
                          {0.7, 0.3, 0.4, 0.6},
                          {centre, centre + 1, 0.5, centre},
                          values(4, variance),
                          {},
                          {0.7, 0.3, 0.5, 0.5}};
      const fitted got = fit(from, {{0, 1, 0, 1, 1}, {}, {5}}, steps(1));
      ASSERT_EQ(got.status, 0) << got.message;
      const values& w = got.found.weights;
      EXPECT_NEAR(w[0] + w[1], 1, 1e-12) << centre << " " << variance;
      EXPECT_NEAR(w[2] + w[3], 1, 1e-12) << centre << " " << variance;
    }
  }
}

TEST(HmmMixture, AClusterOfFewRowsHasComponentsOfWeight0) {
  const data x = {{0, 1, 2, 3, 4, 5, 1000}, {}, {7}};
  for (const int64_t emission : {MLPACKRKT_HMM_FULL, MLPACKRKT_HMM_DIAGONAL}) {
    const fitted got = fit(blank(emission, 2, 3, 1), x, from_rows(0, 0.5));
    ASSERT_EQ(got.status, 0) << got.message;
    const size_t lone = got.found.means[0] == 1000 ? 0 : 3;
    EXPECT_EQ(got.found.weights[lone], 1);
    for (size_t c = lone; c < lone + 3; ++c) {
      EXPECT_EQ(got.found.means[c], 1000);
      EXPECT_EQ(got.found.covariances[c], 0.5);
      if (c > lone) {
        EXPECT_EQ(got.found.weights[c], 0);
      }
    }
  }
}

TEST(HmmMixture, KnownStatesTakeAsManyStepsAsTheSlowest) {
  const data x = {{0, 1, 0, 1, 0, 1, 1.5, 2, 3, 2.5, 4, 5, 2, 1}, {}, {14}};
  codes states(14, 1);
  states[0] = states[1] = 0;
  mlpackrkt_hmm_options o = from_rows(4);
  o.tol = 1e-9;
  const fitted cut =
      fit(blank(MLPACKRKT_HMM_FULL, 2, 2, 1), x, o, states.data());
  ASSERT_EQ(cut.status, 0) << cut.message;
  EXPECT_EQ(cut.n_iter, 4);
  EXPECT_EQ(cut.converged, 0);
  o.n_iter = 1000;
  const fitted free =
      fit(blank(MLPACKRKT_HMM_FULL, 2, 2, 1), x, o, states.data());
  EXPECT_GT(free.n_iter, 4);
  EXPECT_EQ(free.converged, 1);
  EXPECT_EQ(free.found.weights[0] + free.found.weights[1], 1);
}

TEST(HmmMixture, RefusesShapesAndStatesItCannotFit) {
  const data x = draw(kMixtures, {8});
  model symbols = kSymbols;
  symbols.weights = {1, 1, 1};
  EXPECT_EQ(refusal(symbols, draw(kSymbols, {8}), steps(1)),
            "weights: expected them for mixtures alone");
  model single = kMixtures;
  mlpackrkt_hmm borrowed = single.borrowed();
  const mlpackrkt_sequences given = x.borrowed(2);
  double score = 0;
  const auto asked = [&] {
    mlpackrkt_call call = {1, {}};
    EXPECT_NE(mlpackrkt_hmm_predict(&call, &borrowed, &given, nullptr, nullptr,
                                    nullptr, &score),
              0);
    return std::string(call.message);
  };
  borrowed.weights = nullptr;
  EXPECT_EQ(asked(), "weights: expected them for mixtures alone");
  borrowed.n_mix = 0;
  EXPECT_EQ(asked(), "n-mix: expected at least 1");
  const codes few = {0, 0, 0, 0, 0, 0, 0, 1};
  EXPECT_EQ(
      refusal(blank(MLPACKRKT_HMM_FULL, 2, 2, 2), x, from_rows(1), few.data()),
      "states: expected at least 2 rows in each state");
  EXPECT_EQ(refusal(kMixtures, {{0, 0, 1, 1, 9, 9}, {}, {3}}, steps(20)),
            "X: a component has too little variance, even with reg-covar");
}

}  // namespace
