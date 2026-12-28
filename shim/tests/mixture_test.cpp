#include <gtest/gtest.h>

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <limits>
#include <mlpack/core.hpp>
#include <mlpack/methods/gmm.hpp>
#include <random>
#include <stdexcept>
#include <string>
#include <type_traits>
#include <vector>

#include "gaussians.hpp"
#include "guarded.hpp"
#include "mlpackrkt.h"
#include "seed.hpp"

namespace {

using values = std::vector<double>;
using codes = std::vector<int64_t>;

constexpr double kInfinity = std::numeric_limits<double>::infinity();
constexpr int64_t kCols = 3, kComponents = 2;

struct model {
  values weights, means, covariances;
  int64_t cols;
  bool diagonal;

  mlpackrkt_gaussians borrowed() const {
    return {weights.data(),
            means.data(),
            covariances.data(),
            static_cast<int64_t>(weights.size()),
            cols,
            diagonal ? 1 : 0};
  }
};

const model kFull = {{0.25, 0.75},
                     {0, 0, 0, 2, 1, -1},
                     {1, 0.5, 0.25, 0.5, 2, 0, 0.25, 0, 1,  //
                      2, -0.5, 0, -0.5, 1, 0.125, 0, 0.125, 0.5},
                     kCols,
                     false};
const model kDiagonal = {
    {0.25, 0.75}, {0, 0, 0, 2, 1, -1}, {1, 2, 3, 0.5, 1, 0.25}, kCols, true};

values draw(size_t rows) {
  std::mt19937 generator(1);
  std::normal_distribution<> normal;
  values x;
  for (size_t row = 0; row < rows; ++row)
    for (int64_t col = 0; col < kCols; ++col)
      x.push_back(normal(generator) + (row % 3 == 0 ? 0.0 : 1.5));
  return x;
}

struct fitted {
  int status = -1;
  std::string message;
  model found;
  double lower_bound = 0;
  codes n_iter = {-1, -1};
};

fitted fit(const values& x, const model& from,
           mlpackrkt_gaussian_mixture_options options) {
  fitted out;
  out.found = from;
  mlpackrkt_call call = {1, {}};
  out.status = mlpackrkt_gaussian_mixture_fit(
      &call, &options, x.data(), out.found.weights.data(),
      out.found.means.data(), out.found.covariances.data(), &out.lower_bound,
      out.n_iter.data());
  out.message = call.message;
  return out;
}

mlpackrkt_gaussian_mixture_options options_for(const values& x,
                                               const model& from) {
  mlpackrkt_gaussian_mixture_options o = {};
  o.rows = static_cast<int64_t>(x.size()) / from.cols;
  o.cols = from.cols;
  o.n_components = static_cast<int64_t>(from.weights.size());
  o.diagonal = from.diagonal ? 1 : 0;
  o.max_iter = 100;
  o.given = 1;
  o.tol = 1e-3;
  o.reg_covar = 1e-6;
  return o;
}

struct predicted {
  int status = -1;
  std::string message;
  codes labels;
  values probabilities, log_densities;
};

predicted predict(const model& m, const values& x, int64_t cols,
                  bool labels = true, bool probabilities = true,
                  bool log_densities = true, int64_t threads = 1) {
  const mlpackrkt_gaussians borrowed = m.borrowed();
  const size_t rows = x.size() / static_cast<size_t>(cols);
  predicted out;
  out.labels.assign(labels ? rows : 0, -1);
  out.probabilities.assign(probabilities ? rows * m.weights.size() : 0, -1);
  out.log_densities.assign(log_densities ? rows : 0, -1);
  mlpackrkt_call call = {threads, {}};
  out.status = mlpackrkt_gaussian_mixture_predict(
      &call, &borrowed, x.data(), static_cast<int64_t>(rows), cols,
      labels ? out.labels.data() : nullptr,
      probabilities ? out.probabilities.data() : nullptr,
      log_densities ? out.log_densities.data() : nullptr);
  out.message = call.message;
  return out;
}

template <class Mixture, class Part>
Mixture as_mlpack(const model& m) {
  const auto cols = static_cast<size_t>(m.cols);
  std::vector<Part> parts;
  for (size_t c = 0; c < m.weights.size(); ++c) {
    const arma::vec mean(m.means.data() + c * cols, cols);
    if constexpr (std::is_same_v<Mixture, mlpack::DiagonalGMM>)
      parts.emplace_back(mean,
                         arma::vec(m.covariances.data() + c * cols, cols));
    else
      parts.emplace_back(
          mean, arma::mat(m.covariances.data() + c * cols * cols, cols, cols));
  }
  return Mixture(parts, arma::vec(m.weights));
}

mlpack::GMM full_gmm() {
  return as_mlpack<mlpack::GMM, mlpack::GaussianDistribution<>>(kFull);
}

mlpack::DiagonalGMM diagonal_gmm() {
  return as_mlpack<mlpack::DiagonalGMM, mlpack::DiagonalGaussianDistribution<>>(
      kDiagonal);
}

arma::mat as_points(const values& x) {
  return arma::mat(x.data(), kCols, x.size() / kCols);
}

template <class Got, class Want>
void expect_near(const Got& got, const Want& want, double relative) {
  ASSERT_EQ(got.size(), want.size());
  for (size_t i = 0; i < got.size(); ++i)
    EXPECT_NEAR(got[i], want[i], relative * std::abs(want[i])) << i;
}

// Without it mlpack's covariances are symmetric but for their last bits.
struct symmetric {
  void ApplyConstraint(arma::mat& covariance) const {
    covariance = arma::symmatu(covariance);
  }
  void ApplyConstraint(arma::vec&) const {}
};

template <class D, class Mixture>
void expect_mlpacks_steps(const model& from, Mixture direct) {
  const values x = draw(300);
  mlpackrkt_gaussian_mixture_options o = options_for(x, from);
  o.max_iter = 5;
  o.tol = 0;
  o.reg_covar = 0;
  const fitted got = fit(x, from, o);
  ASSERT_EQ(got.status, 0) << got.message;
  EXPECT_EQ(got.n_iter, (codes{5, 0}));

  const mlpackrkt::thread_count alone(1);
  const arma::vec ones(300, arma::fill::ones);
  const double likelihood =
      direct.Train(as_points(x), ones, 1, true,
                   mlpack::EMFit<mlpack::KMeans<>, symmetric, D>(6, 0));
  EXPECT_NEAR(got.lower_bound, likelihood / 300, 1e-12);
  EXPECT_EQ(got.found.weights, arma::conv_to<values>::from(direct.Weights()));
  values means, covariances;
  for (size_t c = 0; c < kComponents; ++c) {
    const auto& part = direct.Component(c);
    means.insert(means.end(), part.Mean().begin(), part.Mean().end());
    covariances.insert(covariances.end(), part.Covariance().begin(),
                       part.Covariance().end());
  }
  EXPECT_EQ(got.found.means, means);
  EXPECT_EQ(got.found.covariances, covariances);
}

TEST(Mixture, TakesTheStepsOfMlpacksOwnEm) {
  expect_mlpacks_steps<mlpack::GaussianDistribution<>>(kFull, full_gmm());
  expect_mlpacks_steps<mlpack::DiagonalGaussianDistribution<>>(kDiagonal,
                                                               diagonal_gmm());
}

TEST(Mixture, TellsWhetherTheToleranceStoppedTheSteps) {
  const values x = draw(300);
  for (const model& from : {kFull, kDiagonal}) {
    mlpackrkt_gaussian_mixture_options o = options_for(x, from);
    const fitted whole = fit(x, from, o);
    ASSERT_EQ(whole.status, 0) << whole.message;
    ASSERT_EQ(whole.n_iter[1], 1);
    const int64_t steps = whole.n_iter[0];
    ASSERT_GT(steps, 2);
    o.max_iter = steps;
    const fitted enough = fit(x, from, o);
    EXPECT_EQ(enough.n_iter, whole.n_iter);
    EXPECT_EQ(enough.found.covariances, whole.found.covariances);
    o.max_iter = steps - 1;
    EXPECT_EQ(fit(x, from, o).n_iter, (codes{steps - 1, 0}));
    o.max_iter = 0;
    const fitted none = fit(x, from, o);
    EXPECT_EQ(none.n_iter, (codes{0, 0}));
    EXPECT_EQ(none.found.means, from.means);
  }
}

TEST(Mixture, PredictsMlpacksLogDensitiesAcrossBlocks) {
  const values x = draw(600);
  arma::vec full, diagonal;
  full_gmm().LogProbability(as_points(x), full);
  diagonal_gmm().LogProbability(as_points(x), diagonal);
  for (const int64_t threads : {1, 4}) {
    expect_near(
        predict(kFull, x, kCols, true, true, true, threads).log_densities, full,
        1e-12);
    expect_near(
        predict(kDiagonal, x, kCols, true, true, true, threads).log_densities,
        diagonal, 1e-12);
  }
}

TEST(Mixture, AComponentWhoseDensityOverflowsHidesNoOther) {
  const values x = {0, 0, 1, 2, 2, 1, 3, 3, 4, 1, 1, 5};
  const auto start = [](double correlation, const values& weights,
                        const values& far = {1e200, 5e199}) {
    return model{weights,
                 {1, 1, far[0], far[1]},
                 {9, 0, 0, 9, 1, correlation, correlation, 1},
                 2,
                 false};
  };
  const predicted plain = predict(start(0, {0.5, 0.5}), x, 2);
  for (const values& far : {values{1e200, 5e199}, values{5e199, 1e200},
                            values{-1e200, -5e199}, values{-5e199, -1e200}}) {
    const predicted correlated = predict(start(0.9, {0.5, 0.5}, far), x, 2);
    ASSERT_EQ(correlated.status, 0) << correlated.message;
    EXPECT_EQ(correlated.log_densities, plain.log_densities);
    EXPECT_EQ(correlated.probabilities, plain.probabilities);
    EXPECT_EQ(correlated.labels, codes(6, 0));
    for (const values& weights : {values{0.5, 0.5}, values{1, 0}}) {
      const model from = start(0.9, weights, far);
      const fitted got = fit(x, from, options_for(x, from));
      ASSERT_EQ(got.status, 0) << got.message;
      EXPECT_EQ(got.found.weights, (values{1, 0}));
      EXPECT_EQ(got.n_iter, (codes{3, 1}));
      EXPECT_GT(got.lower_bound, -kInfinity);
    }
  }
}

TEST(Mixture, SharesAndWeightsAddUpToOneWhereDensitiesRoundToAUnit) {
  const values x = {0, 1, 2, 10, 11, 12};
  for (const bool diagonal : {false, true}) {
    const model from = {{0.5, 0.5}, {1e8, 1e8}, {1, 1}, 1, diagonal};
    EXPECT_EQ(predict(from, x, 1).probabilities, values(12, 0.5));
    for (const int64_t most : {1, 100}) {
      mlpackrkt_gaussian_mixture_options o = options_for(x, from);
      o.max_iter = most;
      const fitted got = fit(x, from, o);
      ASSERT_EQ(got.status, 0) << got.message;
      EXPECT_NEAR(got.found.weights[0] + got.found.weights[1], 1, 1e-12);
    }
  }
}

TEST(Mixture, AnOutputThatIsNotAskedForChangesNothing) {
  const values x = draw(600);
  for (const model& m : {kFull, kDiagonal}) {
    const predicted all = predict(m, x, kCols);
    ASSERT_EQ(all.status, 0) << all.message;
    EXPECT_EQ(predict(m, x, kCols, true, false, false).labels, all.labels);
    EXPECT_EQ(predict(m, x, kCols, false, true, false).probabilities,
              all.probabilities);
    EXPECT_EQ(predict(m, x, kCols, false, false, true).log_densities,
              all.log_densities);
  }
}

struct drawn {
  values x;
  codes components;
};

drawn sample(const model& m, int64_t seed, size_t n) {
  drawn out = {values(n * static_cast<size_t>(m.cols)), codes(n, -1)};
  const mlpackrkt_gaussians borrowed = m.borrowed();
  mlpackrkt_call call = {4, {}};
  EXPECT_EQ(mlpackrkt_gaussian_mixture_sample(
                &call, &borrowed, seed, static_cast<int64_t>(n), out.x.data(),
                out.components.data()),
            0)
      << call.message;
  return out;
}

template <class Mixture>
void expect_drawn(const values& got, const Mixture& m) {
  mlpackrkt::seed_every_thread(7);
  for (size_t row = 0; row < got.size() / kCols; ++row) {
    const arma::vec want = m.Random();
    for (size_t col = 0; col < kCols; ++col)
      ASSERT_NEAR(got[row * kCols + col], want[col], 1e-9);
  }
}

TEST(Mixture, DrawsWhatMlpackDoes) {
  expect_drawn(sample(kFull, 7, 1000).x, full_gmm());
  expect_drawn(sample(kDiagonal, 7, 1000).x, diagonal_gmm());
}

TEST(Mixture, DrawsByWeightWhereTheWeightsRoundToMoreThanOne) {
  for (const double least : {0.0, 1e-17}) {
    const model m = {
        {0.3, 0.1, 0.6, least}, values(4, 0.0), values(4, 1.0), 1, true};
    const codes components = sample(m, 0, 10000).components;
    const auto count = [&](int64_t c) {
      return std::count(components.begin(), components.end(), c);
    };
    EXPECT_NEAR(count(0), 3000, 250);
    EXPECT_NEAR(count(1), 1000, 150);
    EXPECT_NEAR(count(2), 6000, 250);
    EXPECT_EQ(count(3), 0);
  }
}

TEST(Mixture, RefusesWhatItCannotFit) {
  const values x = {0, 1, 3, 4};
  const model from = {{0.5, 0.5}, {0, 4}, {1, 1}, 1, false};
  using options = mlpackrkt_gaussian_mixture_options;
  const auto refusal = [&](auto change, const values& points,
                           const model& start) {
    options o = options_for(points, start);
    change(o);
    testing::internal::CaptureStderr();
    const fitted got = fit(points, start, o);
    EXPECT_EQ(testing::internal::GetCapturedStderr(), "");
    EXPECT_NE(got.status, 0);
    return got.message;
  };
  const auto as_is = [](options&) {};
  EXPECT_EQ(refusal([](options& o) { o.rows = 1; }, x, from),
            "X: expected at least 2 rows");
  EXPECT_EQ(refusal([](options& o) { o.cols = 0; }, x, from),
            "X: expected at least 1 column");
  for (const int64_t n : {0, 5})
    EXPECT_EQ(refusal([&](options& o) { o.n_components = n; }, x, from),
              "n-components: expected at least 1, and at most the rows of X");
  EXPECT_EQ(refusal([](options& o) { o.max_iter = -1; }, x, from),
            "max-iter: expected at least 0");
  for (const double wrong : {-1.0, kInfinity, std::nan("")}) {
    EXPECT_EQ(refusal([&](options& o) { o.tol = wrong; }, x, from),
              "tol: expected a finite number of at least 0");
    EXPECT_EQ(refusal([&](options& o) { o.reg_covar = wrong; }, x, from),
              "reg-covar: expected a finite number of at least 0");
  }
  EXPECT_EQ(refusal(as_is, {0, std::nan(""), 3, 4}, from),
            "X: expected finite values, got +nan.0 at row 1, column 0");
  EXPECT_EQ(refusal(as_is, {0, 1, 1e160, 4}, from),
            "X: the values are too large for their squared distances");
  EXPECT_EQ(refusal(as_is, x, {{0.5, 0.5}, {0, 4}, {1, 0}, 1, false}),
            "covariances: component 1 is not positive definite");
  EXPECT_EQ(refusal(as_is, x, {{0.5, 0.5}, {1e200, 1e200}, {1, 1}, 1, false}),
            "X: row 0 is too far from every component of warm-start");
  for (const int64_t given : {0, 1})
    for (const bool diagonal : {false, true}) {
      const model start = {{0.5, 0.5}, {0, 5}, {1, 1}, 1, diagonal};
      const auto bare = [&](options& o) {
        o.given = given;
        o.reg_covar = 0;
        o.tol = 0;
      };
      EXPECT_EQ(refusal(bare, {0, 0, 5}, start),
                "X: a component has too little variance, even with reg-covar");
      const auto huge = [&](options& o) {
        o.given = given;
        o.reg_covar = 1.7976931348623157e308;
      };
      EXPECT_EQ(refusal(huge, {0, 3e153, 0, 3e153},
                        {{0.5, 0.5}, {0, 0}, {1e307, 1e307}, 1, diagonal}),
                "reg-covar: the value is too large for the variances of X");
    }
}

TEST(Mixture, RefusesWhatItCannotPredictButTellsADensityOfZero) {
  const model m = {{0.5, 0.5}, {0, 3}, {1, 1}, 1, false};
  EXPECT_EQ(predict(m, {0, 1}, 2).message, "X: expected 1 columns, got 2");
  EXPECT_EQ(predict(m, {0, std::nan("")}, 1).message,
            "X: expected finite values, got +nan.0 at row 1, column 0");
  const values far = {0, 1e200, -1e200};
  EXPECT_EQ(predict(m, far, 1).message,
            "X: row 1 is too far from every component");
  const predicted densities = predict(m, far, 1, false, false, true);
  EXPECT_EQ(densities.status, 0) << densities.message;
  EXPECT_EQ(densities.log_densities[1], -kInfinity);
  EXPECT_EQ(densities.log_densities[2], -kInfinity);
}

TEST(Mixture, FindsTheFirstCovarianceThatCannotBeUsed) {
  using found = std::vector<int64_t>;
  const auto check = [](const values& covariances, bool diagonal) {
    const model m = {{0.5, 0.5}, values(4, 0.0), covariances, 2, diagonal};
    mlpackrkt_gaussians borrowed = m.borrowed();
    borrowed.weights = nullptr;
    found out = {-2, -2};
    mlpackrkt_call call = {1, {}};
    testing::internal::CaptureStderr();
    EXPECT_EQ(mlpackrkt_gaussians_check(&call, &borrowed, &out[0], &out[1]), 0);
    EXPECT_EQ(testing::internal::GetCapturedStderr(), "");
    return out;
  };
  constexpr int64_t kAsymmetric = MLPACKRKT_GAUSSIAN_NOT_SYMMETRIC,
                    kIndefinite = MLPACKRKT_GAUSSIAN_NOT_DEFINITE;
  const double almost = std::nextafter(0.5, 1);
  EXPECT_EQ(check({1, 0.5, 0.5, 1, 1, 0, 0, 1}, false), (found{-1, 0}));
  EXPECT_EQ(check({1, 0.5, 0.5, 1, 1, 0.5, almost, 1}, false),
            (found{1, kAsymmetric}));
  EXPECT_EQ(check({1, 1, 1, 1, 1, 0.5, 0, 1}, false), (found{0, kIndefinite}));
  EXPECT_EQ(check({1, 0, 0, 1e-320, 1, 0, 0, 1}, false),
            (found{0, kIndefinite}));
  EXPECT_EQ(check({1, 1, 1, 1}, true), (found{-1, 0}));
  EXPECT_EQ(check({1, 1, 1, 0}, true), (found{1, kIndefinite}));
  EXPECT_EQ(check({1, 1e-320, 0, 1}, true), (found{0, kIndefinite}));
}

template <class D>
void expect_shares_to_count_as_rows() {
  const arma::mat x = as_points(draw(40));
  arma::vec shares(x.n_cols, arma::fill::ones);
  shares.head(10).fill(3);
  const arma::mat repeated =
      arma::join_rows(x, x.head_cols(10), x.head_cols(10));
  const auto step = [](const arma::mat& points, const arma::vec& weighed) {
    std::vector<D> parts = {D(points.n_rows)};
    arma::vec weights = {1};
    mlpack::EMFit<mlpack::KMeans<>, mlpackrkt::regularised, D> em(
        2, 0, mlpack::KMeans<>(), mlpackrkt::regularised(0.5));
    em.Estimate(points, weighed, parts, weights, true);
    return parts[0];
  };
  const D some = step(x, shares);
  const D all = step(repeated, arma::vec(repeated.n_cols, arma::fill::ones));
  EXPECT_LT(arma::abs(some.Mean() - all.Mean()).max(), 1e-14);
  EXPECT_LT(arma::abs(some.Covariance() - all.Covariance()).max(), 1e-14);
}

TEST(Mixture, ItsPolicyServesRowsThatWeighDifferently) {
  expect_shares_to_count_as_rows<mlpackrkt::full>();
  expect_shares_to_count_as_rows<mlpackrkt::diagonal>();
}

TEST(Mixture, ItsPolicyRefusesInTheWordsOfItsCaller) {
  mlpackrkt::regularised policy(0, "a state");
  arma::mat covariance(2, 2, arma::fill::zeros);
  try {
    policy.ApplyConstraint(covariance);
    FAIL();
  } catch (const std::invalid_argument& refusal) {
    EXPECT_STREQ(refusal.what(), "a state");
  }
}

}  // namespace
