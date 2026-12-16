#include <gtest/gtest.h>

#include <limits>
#include <mlpack/core/data/scaler_methods/max_abs_scaler.hpp>
#include <mlpack/core/data/scaler_methods/min_max_scaler.hpp>
#include <mlpack/core/data/scaler_methods/standard_scaler.hpp>
#include <string>
#include <vector>

#include "mlpackrkt.h"

namespace {

using values = std::vector<double>;

constexpr int64_t kRows = 4;
constexpr int64_t kCols = 3;
// The last column is constant.
const values kX = {1, -8, 0.1, 2, 4, 0.1, 4, 0.5, 0.1, 9, 2, 0.1};

struct transformed {
  mlpackrkt_call call = {1, {}};
  values out = values(kX.size());
};

values multiply_add(const values& x, const values& factor, const values& term) {
  transformed t;
  EXPECT_EQ(mlpackrkt_multiply_add(&t.call, x.data(), kRows, kCols,
                                   factor.data(), term.data(), t.out.data()),
            0);
  return t.out;
}

values subtract_divide(const values& x, const values& term,
                       const values& divisor) {
  transformed t;
  EXPECT_EQ(
      mlpackrkt_subtract_divide(&t.call, x.data(), kRows, kCols, term.data(),
                                divisor.data(), t.out.data()),
      0);
  return t.out;
}

// What mlpack's own Transform and InverseTransform give for kX.
template <class Scaler>
void by_mlpack(Scaler scaler, values& scaled, values& restored) {
  const arma::mat x(const_cast<double*>(kX.data()), kCols, kRows, false, true);
  arma::mat there, back;
  scaler.Fit(x);
  scaler.Transform(x, there);
  scaler.InverseTransform(there, back);
  scaled.assign(there.begin(), there.end());
  restored.assign(back.begin(), back.end());
}

void expect_near(const values& got, const values& want) {
  ASSERT_EQ(got.size(), want.size());
  for (size_t i = 0; i < got.size(); ++i)
    EXPECT_NEAR(got[i], want[i], 1e-13) << "element " << i;
}

TEST(Scalers, StandardMatchesMlpack) {
  mlpackrkt_call call = {1, {}};
  values mean(kCols), scale(kCols), scaled, restored;
  ASSERT_EQ(mlpackrkt_standard_scaler_fit(&call, kX.data(), kRows, kCols,
                                          mean.data(), scale.data()),
            0);
  EXPECT_EQ(scale[2], 1);
  by_mlpack(mlpack::StandardScaler(), scaled, restored);
  expect_near(subtract_divide(kX, mean, scale), scaled);
  expect_near(multiply_add(scaled, scale, mean), restored);
}

TEST(Scalers, MinMaxMatchesMlpack) {
  mlpackrkt_call call = {1, {}};
  values low(kCols), high(kCols), scale(kCols), min(kCols), scaled, restored;
  ASSERT_EQ(mlpackrkt_min_max_scaler_fit(&call, kX.data(), kRows, kCols, -1, 3,
                                         low.data(), high.data(), scale.data(),
                                         min.data()),
            0);
  EXPECT_EQ(low, (values{1, -8, 0.1}));
  EXPECT_EQ(high, (values{9, 4, 0.1}));
  by_mlpack(mlpack::MinMaxScaler(-1, 3), scaled, restored);
  expect_near(multiply_add(kX, scale, min), scaled);
  expect_near(subtract_divide(scaled, min, scale), restored);
}

TEST(Scalers, MaxAbsMatchesMlpack) {
  mlpackrkt_call call = {1, {}};
  values scale(kCols), scaled, restored;
  ASSERT_EQ(mlpackrkt_max_abs_scaler_fit(&call, kX.data(), kRows, kCols,
                                         scale.data()),
            0);
  EXPECT_EQ(scale, (values{9, 8, 0.1}));
  by_mlpack(mlpack::MaxAbsScaler(), scaled, restored);
  transformed t;
  ASSERT_EQ(mlpackrkt_subtract_divide(&t.call, kX.data(), kRows, kCols, nullptr,
                                      scale.data(), t.out.data()),
            0);
  EXPECT_EQ(t.out, scaled);
  ASSERT_EQ(mlpackrkt_multiply_add(&t.call, scaled.data(), kRows, kCols,
                                   scale.data(), nullptr, t.out.data()),
            0);
  EXPECT_EQ(t.out, restored);
}

TEST(Scalers, NonFiniteValuesAreRefused) {
  mlpackrkt_call call = {1, {}};
  values mean(1), scale(1);
  const double nan = std::numeric_limits<double>::quiet_NaN();
  EXPECT_EQ(mlpackrkt_standard_scaler_fit(&call, &nan, 1, 1, mean.data(),
                                          scale.data()),
            1);
  EXPECT_EQ(std::string(call.message),
            "X: expected finite values, got +nan.0 at row 0, column 0");
  const values wide = {-1.7e308, 1.7e308};
  EXPECT_EQ(mlpackrkt_standard_scaler_fit(&call, wide.data(), 2, 1, mean.data(),
                                          scale.data()),
            1);
  EXPECT_EQ(std::string(call.message),
            "X: the values are too large for their squares");
  EXPECT_EQ(mlpackrkt_standard_scaler_fit(&call, wide.data(), 2, 1, mean.data(),
                                          nullptr),
            0);
  EXPECT_EQ(mean[0], 0);
  values high(1), min(1);
  EXPECT_EQ(
      mlpackrkt_min_max_scaler_fit(&call, wide.data(), 2, 1, 0, 1, mean.data(),
                                   high.data(), scale.data(), min.data()),
      1);
  EXPECT_EQ(std::string(call.message),
            "X: a column's range is too large or too small for feature-range");
  const double small = 1e-300, large = 1e300;
  double out = 0;
  EXPECT_EQ(
      mlpackrkt_subtract_divide(&call, &large, 1, 1, nullptr, &small, &out), 1);
  EXPECT_EQ(std::string(call.message), "X: the scaled values are not finite");
}

}  // namespace
