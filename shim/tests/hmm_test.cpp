#include <gtest/gtest.h>

#include <algorithm>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <limits>
#include <mlpack/core.hpp>
#include <mlpack/methods/hmm.hpp>
#include <random>
#include <string>
#include <type_traits>
#include <utility>
#include <vector>

#include "mlpackrkt.h"

namespace {

using values = std::vector<double>;
using codes = std::vector<int64_t>;

constexpr double kInfinity = std::numeric_limits<double>::infinity();

struct model {
  int64_t emission, n_features;
  values startprob, transmat, means, covariances, emissionprob;

  int64_t states() const {
    return static_cast<int64_t>(startprob.size());
  }

  mlpackrkt_hmm borrowed() {
    return {startprob.data(), transmat.data(),    nullptr,
            means.data(),     covariances.data(), emissionprob.data(),
            emission,         states(),           1,
            n_features};
  }

  std::vector<values> arrays() const {
    return {startprob, transmat, means, covariances, emissionprob};
  }
};

const model kSymbols = {MLPACKRKT_HMM_CATEGORICAL,
                        4,
                        {0.5, 0.3, 0.2},
                        {0.8, 0.1, 0.1, 0.25, 0.5, 0.25, 0.2, 0.2, 0.6},
                        {},
                        {},
                        {0.7, 0.1, 0.1, 0.1, 0.1, 0.4, 0.4, 0.1,  //
                         0.25, 0.125, 0.125, 0.5}};
const model kOneState = {MLPACKRKT_HMM_CATEGORICAL, 4, {1}, {1}, {}, {},
                         {0.4, 0.3, 0.2, 0.1}};
const model kFull = {MLPACKRKT_HMM_FULL,
                     2,
                     {0.75, 0.25},
                     {0.75, 0.25, 0.5, 0.5},
                     {0, 0, 2, 1},
                     {1, 0.5, 0.5, 2, 2, -0.5, -0.5, 1},
                     {}};
const model kDiagonal = {MLPACKRKT_HMM_DIAGONAL,
                         2,
                         {0.75, 0.25},
                         {0.75, 0.25, 0.5, 0.5},
                         {0, 0, 2, 1},
                         {1, 2, 0.5, 1},
                         {}};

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

data draw_symbols(const codes& lengths) {
  std::mt19937 generator(1);
  data x;
  x.lengths = lengths;
  for (const int64_t length : lengths)
    for (int64_t row = 0; row < length; ++row)
      x.symbols.push_back(
          static_cast<int64_t>(generator() % (row / 7 % 2 ? 4 : 2)));
  return x;
}

data draw_rows(const codes& lengths) {
  std::mt19937 generator(1);
  std::normal_distribution<> normal;
  data x;
  x.lengths = lengths;
  for (const int64_t length : lengths)
    for (int64_t row = 0; row < 2 * length; ++row)
      x.rows.push_back(normal(generator) + (row / 14 % 2 ? 0.0 : 2.0));
  return x;
}

data draw(const model& m, const codes& lengths) {
  return m.emission == MLPACKRKT_HMM_CATEGORICAL ? draw_symbols(lengths)
                                                 : draw_rows(lengths);
}

const codes kOneSequence = {200}, kSequences = {60, 1, 100, 2, 37};

struct fitted {
  int status = -1;
  std::string message;
  model found;
  double log_likelihood = 0;
  int64_t n_iter = -1, converged = -1;
};

mlpackrkt_hmm_options steps(int64_t n_iter, double tol = 0) {
  return {n_iter, 0, 1, tol, 0};
}

fitted fit(const model& from, const data& x, mlpackrkt_hmm_options options,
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

template <class D>
D emission_of(const model& m, size_t state) {
  const auto d = static_cast<size_t>(m.n_features);
  if constexpr (std::is_same_v<D, mlpack::DiscreteDistribution<>>)
    return D({arma::vec(m.emissionprob.data() + state * d, d)});
  else
    return D(arma::vec(m.means.data() + state * d, d),
             arma::mat(m.covariances.data() + state * d * d, d, d));
}

template <class D>
mlpack::HMM<D> as_mlpack(const model& m) {
  const auto n = static_cast<size_t>(m.states());
  std::vector<D> emissions;
  for (size_t state = 0; state < n; ++state)
    emissions.push_back(emission_of<D>(m, state));
  return mlpack::HMM<D>(arma::vec(m.startprob.data(), n),
                        arma::mat(m.transmat.data(), n, n), emissions);
}

// mlpack compares the first likelihood with 0 and the second with the first, so
// a tolerance just below the likelihood lets it take one step.
template <class D>
void take_one_step(mlpack::HMM<D>& hmm, const std::vector<arma::mat>& x) {
  double likelihood = 0;
  for (const arma::mat& sequence : x)
    likelihood += std::as_const(hmm).LogLikelihood(sequence);
  hmm.Tolerance() = std::abs(likelihood) * 0.999;
  hmm.Train(x);
}

template <class Got>
void expect_near(const Got& got, const values& want, double tolerance) {
  ASSERT_EQ(got.n_elem, want.size());
  double largest = 0;
  for (const double w : want)
    largest = std::max(largest, std::abs(w));
  for (size_t i = 0; i < want.size(); ++i)
    EXPECT_NEAR(got[i], want[i], tolerance * largest) << i;
}

template <class D>
void expect_near(const mlpack::HMM<D>& hmm, const model& m, double tolerance) {
  expect_near(hmm.Initial(), m.startprob, tolerance);
  expect_near(hmm.Transition(), m.transmat, tolerance);
  const auto d = static_cast<size_t>(m.n_features);
  for (size_t state = 0; state < hmm.Emission().size(); ++state) {
    const D& emission = hmm.Emission()[state];
    const auto row = [&](const values& all, size_t cells) {
      const auto first = all.begin() + static_cast<ptrdiff_t>(state * cells);
      return values(first, first + static_cast<ptrdiff_t>(cells));
    };
    if constexpr (std::is_same_v<D, mlpack::DiscreteDistribution<>>) {
      expect_near(emission.Probabilities(), row(m.emissionprob, d), tolerance);
    } else {
      expect_near(emission.Mean(), row(m.means, d), tolerance);
      expect_near(emission.Covariance(), row(m.covariances, d * d), tolerance);
    }
  }
}

// The fit's parameters after n steps are mlpack's after n calls of one step, so
// its count of them is right.
template <class D>
void expect_mlpacks_steps(const model& from, int64_t most, double tolerance) {
  for (const codes& lengths : {kOneSequence, kSequences}) {
    const data x = draw(from, lengths);
    const auto sequences = x.sequences(static_cast<size_t>(from.n_features));
    mlpack::HMM<D> direct = as_mlpack<D>(from);
    for (int64_t n = 0; n <= most; ++n) {
      const fitted got = fit(from, x, steps(n));
      ASSERT_EQ(got.status, 0) << got.message;
      EXPECT_EQ(got.n_iter, n);
      EXPECT_EQ(got.converged, 0);
      expect_near(std::as_const(direct), got.found, tolerance);
      take_one_step(direct, sequences);
    }
  }
}

TEST(Hmm, TakesTheStepsOfMlpacksOwnTraining) {
  expect_mlpacks_steps<mlpack::DiscreteDistribution<>>(kSymbols, 20, 1e-15);
  expect_mlpacks_steps<mlpack::DiscreteDistribution<>>(kOneState, 3, 1e-15);
  expect_mlpacks_steps<mlpack::GaussianDistribution<>>(kFull, 10, 1e-10);
}

TEST(Hmm, TakesOneMoreStepAfterTheToleranceIsMet) {
  for (const model& from : {kSymbols, kOneState, kFull, kDiagonal}) {
    for (const codes& lengths : {kOneSequence, kSequences}) {
      const data x = draw(from, lengths);
      constexpr double kTol = 1e-2;
      int64_t want = 1;
      for (double before = fit(from, x, steps(0)).log_likelihood;; ++want) {
        const double after = fit(from, x, steps(want)).log_likelihood;
        if (std::abs(after - before) < kTol)
          break;
        before = after;
      }
      ++want;
      const fitted free = fit(from, x, steps(1000, kTol));
      EXPECT_EQ(free.n_iter, want);
      EXPECT_EQ(free.converged, 1);
      EXPECT_EQ(free.found.arrays(), fit(from, x, steps(want)).found.arrays());
      EXPECT_EQ(fit(from, x, steps(want, kTol)).converged, 1);
      const fitted cut = fit(from, x, steps(want - 1, kTol));
      EXPECT_EQ(cut.n_iter, want - 1);
      EXPECT_EQ(cut.converged, 0);
    }
  }
}

TEST(Hmm, CountsStepsPastMlpacksOwnLimit) {
  const data x = draw(kSymbols, {20});
  for (const int64_t n : {999, 1000, 1001, 2000, 2001}) {
    const fitted got = fit(kSymbols, x, steps(n));
    ASSERT_EQ(got.status, 0) << got.message;
    EXPECT_EQ(got.n_iter, n);
    EXPECT_EQ(got.converged, 0);
  }
}

TEST(Hmm, AFitLeavesNothingForTheNext) {
  for (const model& from : {kSymbols, kFull, kDiagonal}) {
    const data x = draw(from, kSequences);
    const fitted alone = fit(from, x, steps(4));
    fit(from, x, steps(50, 0.5));
    fit(from, {{std::nan("")}, {}, {1}}, steps(1));
    const fitted again = fit(from, x, steps(4));
    EXPECT_EQ(again.found.arrays(), alone.found.arrays());
    EXPECT_EQ(again.n_iter, 4);
    EXPECT_EQ(fit(again.found, x, steps(3)).n_iter, 3);
  }
}

struct predicted {
  int status = -1;
  std::string message;
  codes states;
  values probabilities;
  double path = 1, score = 1;
};

predicted predict(model m, const data& x, bool states = true, bool path = true,
                  bool probabilities = true, bool score = true) {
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

TEST(Hmm, AnOutputThatIsNotAskedForChangesNothing) {
  for (const model& m : {kSymbols, kOneState, kFull, kDiagonal}) {
    const data x = draw(m, kSequences);
    const predicted all = predict(m, x);
    ASSERT_EQ(all.status, 0) << all.message;
    EXPECT_EQ(predict(m, x, true, false, false, false).states, all.states);
    EXPECT_EQ(predict(m, x, false, true, false, false).path, all.path);
    EXPECT_EQ(predict(m, x, false, false, true, false).probabilities,
              all.probabilities);
    EXPECT_EQ(predict(m, x, false, false, false, true).score, all.score);
  }
}

struct sampled {
  codes symbols = codes(1000, -1), states = codes(1000, -1);
};

sampled sample(model m) {
  const mlpackrkt_hmm borrowed = m.borrowed();
  sampled out;
  mlpackrkt_call call = {1, {}};
  EXPECT_EQ(mlpackrkt_hmm_sample(&call, &borrowed, 0, 1000, nullptr,
                                 out.symbols.data(), out.states.data()),
            0)
      << call.message;
  return out;
}

// mlpack leaves a state unset where its draw is more than the sum of the
// transitions, which rounding can put below 1.
TEST(Hmm, DrawsTheSameStatesWhateverTheTransitionsAddUpTo) {
  model quarter = kSymbols;
  for (double& chance : quarter.transmat)
    chance /= 4;
  // First: a state left unset can hold what the last sample left in memory.
  const sampled scaled = sample(quarter), whole = sample(kSymbols);
  EXPECT_EQ(scaled.states, whole.states);
  EXPECT_EQ(scaled.symbols, whole.symbols);
}

TEST(Hmm, UsesSharesAsTheyAreGiven) {
  model m = kOneState;
  m.emissionprob = {0.5, 0.5 + 8e-9, 0, 0};
  EXPECT_DOUBLE_EQ(predict(m, {{}, {1}, {1}}).score, std::log(0.5 + 8e-9));
}

std::string refusal(const model& m, const data& x,
                    const mlpackrkt_hmm_options& options,
                    const int64_t* states = nullptr) {
  testing::internal::CaptureStderr();
  const fitted got = fit(m, x, options, states);
  EXPECT_EQ(testing::internal::GetCapturedStderr(), "");
  EXPECT_NE(got.status, 0);
  return got.message;
}

TEST(Hmm, RefusesOptionsAndShapesItCannotFit) {
  const data x = draw(kSymbols, {5});
  const auto changed = [&](auto change) {
    mlpackrkt_hmm_options o = steps(1);
    change(o);
    return refusal(kSymbols, x, o);
  };
  using options = mlpackrkt_hmm_options;
  EXPECT_EQ(changed([](options& o) { o.n_iter = -1; }),
            "n-iter: expected at least 0");
  for (const double wrong : {-1.0, kInfinity, std::nan("")}) {
    EXPECT_EQ(changed([&](options& o) { o.tol = wrong; }),
              "tol: expected a finite number of at least 0");
    EXPECT_EQ(changed([&](options& o) { o.reg_covar = wrong; }),
              "reg-covar: expected a finite number of at least 0");
  }
  model other = kSymbols;
  other.emission = 3;
  EXPECT_EQ(refusal(other, x, steps(1)),
            "emission: expected a kind from 0 to 2");
  for (const codes& lengths : {codes{4}, codes{6}, codes{5, 0}, codes{-1, 6}}) {
    data wrong = x;
    wrong.lengths = lengths;
    EXPECT_EQ(refusal(kSymbols, wrong, steps(1)),
              "lengths: expected lengths of at least 1 with the sum of the "
              "rows");
  }
  EXPECT_EQ(refusal(kSymbols, draw_rows({8}), steps(1)),
            "X: expected symbols for a categorical model, and rows for others");
}

TEST(Hmm, RefusesValuesThatMlpackWouldReportOnStandardError) {
  EXPECT_EQ(refusal(kSymbols, {{}, {0, 4, 1}, {3}}, steps(1)),
            "X: expected symbols from 0 to 3, got 4 at element 1");
  EXPECT_EQ(refusal(kSymbols, {{}, {0, 1, -1}, {3}}, steps(1)),
            "X: expected symbols from 0 to 3, got -1 at element 2");
  mlpackrkt_hmm_options alone = steps(1);
  alone.given = 0;
  const data x = {{}, {0, 1, 2, 3}, {4}};
  const codes missing = {0, 2, 2, 0}, outside = {0, 1, 2, 3};
  EXPECT_EQ(refusal(kSymbols, x, alone, missing.data()),
            "states: no row is in state 1");
  EXPECT_EQ(refusal(kSymbols, x, alone, outside.data()),
            "states: expected states of the model, got 3");
  EXPECT_EQ(refusal(kSymbols, x, steps(1), missing.data()),
            "states: expected none with a start");
  model never = kSymbols;
  for (const size_t state : {0, 1, 2})
    never.emissionprob[state * 4 + 2] = 0;
  EXPECT_EQ(refusal(never, x, steps(1)),
            "X: row 2 is impossible under warm-start");
  testing::internal::CaptureStderr();
  EXPECT_EQ(predict(never, x).message,
            "X: row 2 is impossible under the model");
  const predicted scored = predict(never, x, false, false, false, true);
  EXPECT_EQ(testing::internal::GetCapturedStderr(), "");
  EXPECT_EQ(scored.status, 0);
  EXPECT_EQ(scored.score, -kInfinity);
}

TEST(Hmm, TransitionsAddUpTo1FromAStateThatIsAllButNeverLeft) {
  mlpackrkt_hmm_options o = steps(10);
  o.given = 0;
  o.reg_covar = 1e-6;
  for (const int64_t emission : {MLPACKRKT_HMM_FULL, MLPACKRKT_HMM_DIAGONAL}) {
    const model blank = {emission,  1,         values(2), values(4),
                         values(2), values(2), {}};
    for (const double last : {50.0, 1e3, 1e4, 1e6}) {
      const data x = {{0, 1, 0, 1, 1, 0, 1, 0, 0, 1, last}, {}, {11}};
      const fitted got = fit(blank, x, o);
      ASSERT_EQ(got.status, 0) << got.message;
      const values& p = got.found.transmat;
      EXPECT_NEAR(p[0] + p[1], 1, 1e-12) << last;
      EXPECT_NEAR(p[2] + p[3], 1, 1e-12) << last;
    }
  }
}

TEST(Hmm, RefusesAStateWithoutVariance) {
  const data x = {{0, 0, 1, 1, 9, 9}, {}, {3}};
  EXPECT_EQ(refusal(kFull, x, steps(20)),
            "X: a state has too little variance, even with reg-covar");
}

}  // namespace
