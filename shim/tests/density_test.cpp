#include <gtest/gtest.h>

#include <algorithm>
#include <cmath>
#include <limits>
#include <memory>
#include <random>
#include <string>
#include <thread>
#include <vector>

#include "density_entries.hpp"
#include "mlpackrkt.h"

namespace {

using density_entries::densities;
using density_entries::fit;
using density_entries::kernels;
using density_entries::log_sum;
using density_entries::matrix;
using density_entries::model;
using density_entries::outcome;
using density_entries::settings;

matrix normal(int64_t rows, int64_t cols, unsigned seed) {
  std::mt19937_64 generator(seed);
  std::normal_distribution<double> draw;
  matrix x(rows * cols);
  for (double& value : x)
    value = draw(generator);
  return x;
}

TEST(Density, AgreesWithEveryPair) {
  for (const int64_t cols : {1, 3, 64}) {
    const matrix x = normal(400, cols, 1);
    matrix queries = normal(90, cols, 2);
    // A third of them far from every row.
    for (size_t i = 0; i < 30 * static_cast<size_t>(cols); ++i)
      queries[i] += 40;
    const model fitted = fit(x, cols);
    for (const int64_t kernel : kernels)
      for (const double bandwidth : {0.2, 1.5, 12.0}) {
        const settings given = {kernel, bandwidth, 0, -2.5};
        const matrix found = densities(fitted, queries, cols, given).densities;
        for (size_t i = 0; i < found.size(); ++i) {
          const double want = log_sum(x, &queries[i * cols], cols, given);
          if (std::isinf(want))
            EXPECT_EQ(found[i], want);
          else
            EXPECT_NEAR(found[i], want, 1e-12 * std::max(1e3, -want))
                << kernel << " " << bandwidth;
        }
      }
  }
}

TEST(Density, EndlessKernelsReachFarRows) {
  const model fitted = fit({0, 1, 1}, 1);
  const matrix far = {1001, -1e6};
  const matrix gaussian = densities(fitted, far, 1, {}).densities;
  EXPECT_DOUBLE_EQ(gaussian[0], std::log(2) - 5e5);
  EXPECT_DOUBLE_EQ(gaussian[1], -5e11);
  const matrix exponential =
      densities(fitted, far, 1, {MLPACKRKT_EXPONENTIAL, 0.5}).densities;
  EXPECT_DOUBLE_EQ(exponential[0], std::log(2 + std::exp(-2)) - 2000);
  EXPECT_DOUBLE_EQ(exponential[1], std::log(1 + 2 * std::exp(-2)) - 2e6);
  const double never = -std::numeric_limits<double>::infinity();
  for (const int64_t kernel :
       {MLPACKRKT_TOPHAT, MLPACKRKT_EPANECHNIKOV, MLPACKRKT_LINEAR})
    EXPECT_EQ(densities(fitted, far, 1, {kernel}).densities,
              (matrix{never, never}));
}

TEST(Density, BandwidthsOfAnySizeGiveNumbers) {
  const model fitted = fit({0, 0, 3}, 1);
  for (const int64_t kernel : kernels)
    for (const double bandwidth : {5e-324, 1e-300, 1e300}) {
      const matrix found =
          densities(fitted, {0, 1}, 1, {kernel, bandwidth}).densities;
      EXPECT_DOUBLE_EQ(found[0], std::log(bandwidth < 1 ? 2 : 3));
      EXPECT_FALSE(std::isnan(found[1])) << kernel << " " << bandwidth;
    }
}

TEST(Density, ErrorsAreWithinTheTolerance) {
  const matrix x = normal(3000, 2, 3), queries = normal(200, 2, 4);
  const model fitted = fit(x, 2);
  for (const int64_t kernel : kernels)
    for (const double rtol : {1e-6, 0.1}) {
      const matrix exact =
          densities(fitted, queries, 2, {kernel, 0.7}).densities;
      const matrix near =
          densities(fitted, queries, 2, {kernel, 0.7, rtol}).densities;
      for (size_t i = 0; i < exact.size(); ++i)
        if (std::isfinite(exact[i]))
          EXPECT_LE(std::abs(std::expm1(near[i] - exact[i])), rtol * 1.001);
        else
          EXPECT_EQ(near[i], exact[i]);
    }
}

TEST(Density, ThreadsShareAModel) {
  const matrix x = normal(1500, 3, 5);
  const model fitted = fit(x, 3);
  for (const int64_t kernel : {MLPACKRKT_GAUSSIAN, MLPACKRKT_TOPHAT}) {
    const settings given = {kernel, 0.5};
    const matrix alone = densities(fitted, x, 3, given, 1).densities;
    std::vector<matrix> found(4);
    std::vector<std::thread> threads;
    for (size_t i = 0; i < found.size(); ++i)
      threads.emplace_back([&, i] {
        found[i] = densities(fitted, x, 3, given, int(i) + 1).densities;
      });
    for (std::thread& thread : threads)
      thread.join();
    for (const matrix& one : found)
      EXPECT_EQ(one, alone);
  }
}

TEST(Density, Refusals) {
  mlpackrkt_call call = {1, {}};
  mlpackrkt_density* none = nullptr;
  const double bad = std::nan(""), huge = 1e200;
  EXPECT_EQ(mlpackrkt_density_fit(&call, &bad, 1, 1, &none), 1);
  EXPECT_EQ(none, nullptr);
  EXPECT_STREQ(call.message,
               "X: expected finite values, got +nan.0 at row 0, column 0");
  mlpackrkt_density_free(none);

  const model fitted = fit({0, 1, 2}, 1);
  const auto refusal = [&](const matrix& x, const settings& given) {
    return densities(fitted, x, 1, given).message;
  };
  EXPECT_EQ(refusal({huge}, {}),
            "X: the values are too large for their distances");
  EXPECT_EQ(refusal({1}, {MLPACKRKT_GAUSSIAN, 0}),
            "bandwidth: expected more than 0");
  EXPECT_EQ(refusal({1}, {MLPACKRKT_GAUSSIAN, 1, 2}),
            "rtol: expected from 0 to 1");
  EXPECT_EQ(refusal({1}, {9}), "kernel: unknown code");
}

}  // namespace
