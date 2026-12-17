#include <gtest/gtest.h>

#include <cmath>
#include <limits>
#include <string>
#include <vector>

#include "mlpackrkt.h"

namespace {

using values = std::vector<double>;

struct pca {
  mlpackrkt_call call = {1, {}};
  int64_t rows, cols, kept;
  values components, variance, mean;
  int status;

  pca(const values& x, int64_t rows, int64_t cols)
      : rows(rows),
        cols(cols),
        kept(std::min(rows, cols)),
        components(kept * cols),
        variance(kept),
        mean(cols),
        status(mlpackrkt_pca_fit(&call, x.data(), rows, cols, components.data(),
                                 variance.data(), mean.data())) {}

  values project(const values& x) {
    values out(x.size() / cols * kept);
    EXPECT_EQ(
        mlpackrkt_project(&call, x.data(), x.size() / cols, cols,
                          components.data(), kept, mean.data(), out.data()),
        0);
    return out;
  }

  values reconstruct(const values& x) {
    values out(x.size() / kept * cols);
    EXPECT_EQ(
        mlpackrkt_reconstruct(&call, x.data(), x.size() / kept, kept,
                              components.data(), cols, mean.data(), out.data()),
        0);
    return out;
  }
};

void expect_near(const values& got, const values& want) {
  ASSERT_EQ(got.size(), want.size());
  for (size_t i = 0; i < got.size(); ++i)
    EXPECT_NEAR(got[i], want[i], 1e-12) << "element " << i;
}

TEST(Pca, FindsTheAxesInOrderOfVariance) {
  const values x = {5, 2, -3, 2, 1, 3, 1, 1};
  pca fit(x, 4, 2);
  ASSERT_EQ(fit.status, 0);
  expect_near(fit.components, {1, 0, 0, 1});
  expect_near(fit.variance, {32.0 / 3, 2.0 / 3});
  expect_near(fit.mean, {1, 2});
  expect_near(fit.project(x), {4, 0, -4, 0, 0, 1, 0, -1});
  expect_near(fit.reconstruct(fit.project(x)), x);
}

TEST(Pca, MoreColumnsThanRows) {
  const values x = {1, 0, 2, 5, 3, 1, 0, 1, 2, 4, 4, 1};
  pca fit(x, 3, 4);
  ASSERT_EQ(fit.status, 0);
  EXPECT_NEAR(fit.variance[2], 0, 1e-12);
  expect_near(fit.reconstruct(fit.project(x)), x);
}

TEST(Pca, BadValuesAreRefused) {
  EXPECT_EQ(std::string(pca({1, 2}, 1, 2).call.message),
            "X: expected at least 2 rows");
  EXPECT_EQ(
      std::string(
          pca({1, std::numeric_limits<double>::infinity()}, 2, 1).call.message),
      "X: expected finite values, got +inf.0 at row 1, column 0");
  EXPECT_EQ(std::string(pca({1e200, 0}, 2, 1).call.message),
            "X: the values are too large for their squares");
}

}  // namespace
