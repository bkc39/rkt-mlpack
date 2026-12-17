#include <gtest/gtest.h>

#include <cmath>
#include <string>
#include <vector>

#include "mlpackrkt.h"

namespace {

using values = std::vector<double>;

// Of rank 2, and not negative.
const values kX = {1, 2, 0, 2, 4, 0, 0, 1, 3, 1, 3, 3, 0, 2, 6};

struct nmf {
  mlpackrkt_call call = {1, {}};
  mlpackrkt_nmf_options options;
  values components, scores;
  int64_t n_iter = -1;
  double error = -1;
  int status;

  nmf(const values& x, mlpackrkt_nmf_options options, values components = {},
      values scores = {})
      : options(options), components(components), scores(scores) {
    this->components.resize(options.n_components * options.cols);
    this->scores.resize(options.n_components * options.rows);
    status =
        mlpackrkt_nmf_fit(&call, &options, x.data(), this->components.data(),
                          this->scores.data(), &n_iter, &error);
  }

  double fitted(int64_t row, int64_t col) const {
    double sum = 0;
    for (int64_t k = 0; k < options.n_components; ++k)
      sum += scores[row * options.n_components + k] *
             components[k * options.cols + col];
    return sum;
  }
};

TEST(Nmf, EveryUpdateFitsAMatrixOfThatRank) {
  for (int64_t update : {MLPACKRKT_NMF_MU_FROBENIUS,
                         MLPACKRKT_NMF_MU_DIVERGENCE, MLPACKRKT_NMF_ALS}) {
    nmf fit(kX, {5, 3, 2, MLPACKRKT_NMF_INIT_RANDOM, update, 20000, 0, 0});
    ASSERT_EQ(fit.status, 0) << fit.call.message;
    EXPECT_EQ(fit.n_iter, 20000);
    EXPECT_LT(fit.error, 1e-3) << "update " << update;
    for (int64_t i = 0; i < 15; ++i)
      EXPECT_NEAR(fit.fitted(i / 3, i % 3), kX[i], 2e-3);
  }
}

TEST(Nmf, StartsFromTheGivenMatrices) {
  const values components = {1, 2, 0, 0, 1, 3},
               scores = {1, 0, 2, 0, 0, 1, 1, 1, 0, 2};
  nmf fit(
      kX,
      {5, 3, 2, MLPACKRKT_NMF_INIT_GIVEN, MLPACKRKT_NMF_MU_FROBENIUS, 0, 0, 0},
      components, scores);
  ASSERT_EQ(fit.status, 0);
  EXPECT_EQ(fit.n_iter, 0);
  EXPECT_EQ(fit.error, 0);
  EXPECT_EQ(fit.components, components);
  EXPECT_EQ(fit.scores, scores);
}

TEST(Nmf, TheFitDoesNotDependOnTheScale) {
  for (int64_t update : {MLPACKRKT_NMF_MU_FROBENIUS,
                         MLPACKRKT_NMF_MU_DIVERGENCE, MLPACKRKT_NMF_ALS}) {
    const mlpackrkt_nmf_options options = {
        5, 3, 2, MLPACKRKT_NMF_INIT_RANDOM, update, 200, 0, 1e-4};
    const nmf fit(kX, options);
    for (int power : {-900, -60, 60, 500}) {
      values x = kX;
      for (double& value : x)
        value = std::ldexp(value, power);
      const nmf scaled(x, options);
      ASSERT_EQ(scaled.status, 0) << scaled.call.message;
      EXPECT_EQ(scaled.n_iter, fit.n_iter);
      EXPECT_EQ(scaled.error,
                std::ldexp(fit.error, update == MLPACKRKT_NMF_MU_DIVERGENCE
                                          ? power / 2
                                          : power));
      for (size_t i = 0; i < fit.components.size(); ++i)
        EXPECT_EQ(scaled.components[i],
                  std::ldexp(fit.components[i], power / 2));
    }
  }
}

TEST(Nmf, NegativeValuesAreRefused) {
  const mlpackrkt_nmf_options options = {
      2, 2, 1, MLPACKRKT_NMF_INIT_RANDOM, MLPACKRKT_NMF_MU_FROBENIUS, 10, 0, 0};
  EXPECT_EQ(std::string(nmf({1, 2, -0.5, -3}, options).call.message),
            "X: expected no negative values, got -0.5 at row 1, column 0");
}

}  // namespace
