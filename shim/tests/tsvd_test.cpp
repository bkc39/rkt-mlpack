#include <gtest/gtest.h>

#include <cmath>
#include <string>
#include <vector>

#include "mlpackrkt.h"

namespace {

using values = std::vector<double>;

struct tsvd {
  mlpackrkt_call call = {1, {}};
  values components, singular, variance, ratio;
  int status;

  tsvd(const values& x, mlpackrkt_tsvd_options options)
      : components(options.n_components * options.cols),
        singular(options.n_components),
        variance(options.n_components),
        ratio(options.n_components),
        status(mlpackrkt_tsvd_fit(&call, &options, x.data(), components.data(),
                                  singular.data(), variance.data(),
                                  ratio.data())) {}
};

void expect_near(const values& got, const values& want) {
  ASSERT_EQ(got.size(), want.size());
  for (size_t i = 0; i < got.size(); ++i)
    EXPECT_NEAR(got[i], want[i], 1e-12) << "element " << i;
}

TEST(Tsvd, DoesNotCentre) {
  // The columns are orthogonal, with lengths 4 and 2.
  const values x = {2, 1, 2, -1, 2, 1, 2, -1};
  tsvd fit(x, {4, 2, 2, 10, 5, 0});
  ASSERT_EQ(fit.status, 0);
  expect_near(fit.components, {1, 0, 0, 1});
  expect_near(fit.singular, {4, 2});
  expect_near(fit.variance, {0, 1});
  expect_near(fit.ratio, {0, 1});
}

TEST(Tsvd, MoreColumnsThanRows) {
  const values x = {3, 0, 0, 4, 0, 1, 1, 0};
  tsvd fit(x, {2, 4, 1, 10, 5, 0});
  ASSERT_EQ(fit.status, 0);
  expect_near(fit.components, {0.6, 0, 0, 0.8});
  expect_near(fit.singular, {5});
}

TEST(Tsvd, EqualRowsHaveNoVariance) {
  tsvd fit({3, 4, 3, 4}, {2, 2, 1, 10, 5, 0});
  ASSERT_EQ(fit.status, 0);
  expect_near(fit.variance, {0});
  expect_near(fit.ratio, {0});
}

TEST(Tsvd, ValuesWhoseSquaresOverflowAreRefused) {
  tsvd fit({1e200, 1, 2, 3}, {2, 2, 1, 10, 5, 0});
  EXPECT_EQ(std::string(fit.call.message),
            "X: the values are too large for their squares");
}

}  // namespace
