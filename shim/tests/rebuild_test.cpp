#include <gtest/gtest.h>

#include <cstdint>
#include <cstring>
#include <limits>
#include <mlpack/core.hpp>
#include <string>
#include <utility>
#include <vector>

#include "density_entries.hpp"
#include "mlpackrkt.h"
#include "neighbors_entries.hpp"

namespace {

namespace density = density_entries;

using neighbors_entries::fit;
using neighbors_entries::matrix;
using neighbors_entries::model;
using neighbors_entries::normal;
using neighbors_entries::outcome;
using neighbors_entries::ranked;
using neighbors_entries::rebuild;
using neighbors_entries::rebuilt;
using neighbors_entries::region;
using neighbors_entries::rows_of;
using neighbors_entries::within;

constexpr int64_t kCols = 3;
constexpr int64_t kMetrics[] = {MLPACKRKT_EUCLIDEAN, MLPACKRKT_MANHATTAN,
                                MLPACKRKT_CHEBYSHEV, MLPACKRKT_COSINE};

std::vector<uint64_t> bits(const matrix& x) {
  std::vector<uint64_t> out(x.size());
  if (!x.empty())
    std::memcpy(out.data(), x.data(), x.size() * sizeof(double));
  return out;
}

void expect_same(const outcome& got, const outcome& want) {
  ASSERT_EQ(want.status, 0) << want.message;
  ASSERT_EQ(got.status, 0) << got.message;
  EXPECT_EQ(bits(got.distances), bits(want.distances));
  EXPECT_EQ(got.indices, want.indices);
}

TEST(Rebuild, RowsComeBackAsTheyWereGiven) {
  const int64_t rows = 300;
  matrix x = normal(rows, kCols, 1);
  for (int64_t col = 0; col < kCols; ++col)
    x[7 * kCols + col] = x[3 * kCols + col];
  for (const int64_t metric :
       {MLPACKRKT_EUCLIDEAN, MLPACKRKT_MANHATTAN, MLPACKRKT_CHEBYSHEV})
    EXPECT_EQ(bits(rows_of(fit(x, kCols, metric), rows, kCols)), bits(x))
        << metric;
}

TEST(Rebuild, RowsAreRefusedForAnotherShape) {
  const int64_t rows = 300;
  const model fitted = fit(normal(rows, kCols, 1), kCols);
  for (const auto& [asked_rows, asked_cols] :
       {std::pair<int64_t, int64_t>{rows - 1, kCols}, {rows, kCols - 1}}) {
    mlpackrkt_call call = {1, {}};
    matrix out(rows * kCols);
    EXPECT_EQ(mlpackrkt_neighbors_rows(&call, fitted.get(), asked_rows,
                                       asked_cols, out.data()),
              1);
    EXPECT_STREQ(call.message, "x: expected the shape of the fitted rows");
  }
}

TEST(Rebuild, CosineRowsAreUnitRowsAndAreNotDividedAgain) {
  const int64_t rows = 300;
  const matrix x = normal(rows, kCols, 2);
  arma::mat unit(x.data(), kCols, rows);
  for (size_t row = 0; row < unit.n_cols; ++row)
    unit.col(row) /= arma::norm(unit.col(row));
  const matrix expected(unit.begin(), unit.end());
  const matrix given = rows_of(fit(x, kCols, MLPACKRKT_COSINE), rows, kCols);
  EXPECT_EQ(bits(given), bits(expected));
  const rebuilt again = rebuild(given, kCols, MLPACKRKT_COSINE);
  ASSERT_EQ(again.status, 0) << again.message;
  EXPECT_EQ(bits(rows_of(again.fitted, rows, kCols)), bits(given));
  const matrix refit =
      rows_of(fit(given, kCols, MLPACKRKT_COSINE), rows, kCols);
  EXPECT_NE(bits(refit), bits(given));
}

TEST(Rebuild, ARebuiltTreeAnswersEveryQueryWithTheSameBits) {
  const int64_t rows = 500;
  const int64_t k = 4;
  const matrix x = normal(rows, kCols, 3);
  const matrix queries = normal(50, kCols, 4);
  for (const int64_t metric : kMetrics) {
    SCOPED_TRACE(metric);
    const model fitted = fit(x, kCols, metric);
    const rebuilt again = rebuild(rows_of(fitted, rows, kCols), kCols, metric);
    ASSERT_EQ(again.status, 0) << again.message;
    const double radius = metric == MLPACKRKT_COSINE ? 0.05 : 0.6;
    for (const bool furthest : {false, true}) {
      expect_same(ranked(again.fitted, &queries, 50, k, 2, furthest),
                  ranked(fitted, &queries, 50, k, 2, furthest));
      expect_same(ranked(again.fitted, nullptr, rows, k, 2, furthest),
                  ranked(fitted, nullptr, rows, k, 2, furthest));
    }
    for (const matrix* given :
         {&queries, static_cast<const matrix*>(nullptr)}) {
      const int64_t count = given ? 50 : rows;
      const region want = within(fitted, given, count, radius, 2);
      const region got = within(again.fitted, given, count, radius, 2);
      expect_same(got.found, want.found);
      EXPECT_EQ(got.starts, want.starts);
    }
  }
}

TEST(Rebuild, RowsItCannotMeasureAreRefusedByName) {
  const double nan = std::numeric_limits<double>::quiet_NaN();
  const double inf = std::numeric_limits<double>::infinity();
  struct refusal {
    matrix x;
    int64_t metric;
    std::string message;
  };
  const std::vector<refusal> refusals = {
      {{0, 0, 0, nan, 1, 2},
       MLPACKRKT_EUCLIDEAN,
       "rows: expected finite values, got +nan.0 at row 1, column 0"},
      {{0, inf, 0, 1, 1, 2},
       MLPACKRKT_MANHATTAN,
       "rows: expected finite values, got +inf.0 at row 0, column 1"},
      {{0, 0, 0, 1, 1, -inf},
       MLPACKRKT_COSINE,
       "rows: expected finite values, got -inf.0 at row 1, column 2"},
      {{0, 0, 0, 1e300, 1, 2},
       MLPACKRKT_EUCLIDEAN,
       "rows: the values are too large for their distances"},
      {{0, 0, 0, 1e300, 1, 2},
       MLPACKRKT_COSINE,
       "rows: the values are too large for their distances"},
      {{0, 0, 0, 1e308, 1, 2},
       MLPACKRKT_CHEBYSHEV,
       "rows: the values are too large for their distances"},
      {{0, 0, 0, 1, 1, 2}, 7, "metric: unknown code"},
  };
  for (const refusal& r : refusals) {
    const rebuilt got = rebuild(r.x, kCols, r.metric);
    EXPECT_EQ(got.status, 1);
    EXPECT_EQ(got.message, r.message);
    EXPECT_EQ(got.fitted, nullptr);
  }
}

TEST(Rebuild, DensityRowsComeBackAsTheyWereGiven) {
  const int64_t rows = 300;
  matrix x = normal(rows, kCols, 1);
  for (int64_t col = 0; col < kCols; ++col)
    x[7 * kCols + col] = x[3 * kCols + col];
  EXPECT_EQ(bits(density::rows_of(density::fit(x, kCols), rows, kCols)),
            bits(x));
}

TEST(Rebuild, DensityRowsAreRefusedForAnotherShape) {
  const int64_t rows = 300;
  const density::model fitted = density::fit(normal(rows, kCols, 1), kCols);
  for (const auto& [asked_rows, asked_cols] :
       {std::pair<int64_t, int64_t>{rows - 1, kCols}, {rows, kCols - 1}}) {
    mlpackrkt_call call = {1, {}};
    matrix out(rows * kCols);
    EXPECT_EQ(mlpackrkt_density_rows(&call, fitted.get(), asked_rows,
                                     asked_cols, out.data()),
              1);
    EXPECT_STREQ(call.message, "x: expected the shape of the fitted rows");
  }
}

TEST(Rebuild, DensityRowsItCannotMeasureAreRefusedByName) {
  const double nan = std::numeric_limits<double>::quiet_NaN();
  const double inf = std::numeric_limits<double>::infinity();
  const std::vector<std::pair<matrix, std::string>> refusals = {
      {{0, 0, 0, nan, 1, 2},
       "rows: expected finite values, got +nan.0 at row 1, column 0"},
      {{0, inf, 0, 1, 1, 2},
       "rows: expected finite values, got +inf.0 at row 0, column 1"},
      {{0, 0, 0, 1, 1, -inf},
       "rows: expected finite values, got -inf.0 at row 1, column 2"},
      {{0, 0, 0, 1e300, 1, 2},
       "rows: the values are too large for their distances"},
      {{0, 0, 0, 1e308, 1, 2},
       "rows: the values are too large for their distances"},
  };
  for (const auto& [x, message] : refusals) {
    const density::rebuilt got = density::rebuild(x, kCols);
    EXPECT_EQ(got.status, 1);
    EXPECT_EQ(got.message, message);
    EXPECT_EQ(got.fitted, nullptr);
  }
}

TEST(Rebuild, ARebuiltDensityTreeAnswersWithTheSameBits) {
  const int64_t rows = 500;
  const matrix x = normal(rows, kCols, 5);
  const matrix queries = normal(80, kCols, 6);
  const density::model fitted = density::fit(x, kCols);
  const density::rebuilt again =
      density::rebuild(density::rows_of(fitted, rows, kCols), kCols);
  ASSERT_EQ(again.status, 0) << again.message;
  for (const int64_t kernel : density::kernels) {
    for (const double rtol : {0.0, 0.05}) {
      SCOPED_TRACE(testing::Message() << kernel << " " << rtol);
      const density::settings given = {kernel, 0.7, rtol, -1.5};
      const density::outcome want =
          density::densities(fitted, queries, kCols, given);
      const density::outcome got =
          density::densities(again.fitted, queries, kCols, given);
      ASSERT_EQ(want.message, "");
      ASSERT_EQ(got.message, "");
      EXPECT_EQ(bits(got.densities), bits(want.densities));
    }
  }
}

TEST(Rebuild, AZeroRowInACosineTreeIsMeasuredAsItIs) {
  const matrix x = {1, 0, 0, 0, 0, 0, 0, 1, 0};
  const rebuilt again = rebuild(x, kCols, MLPACKRKT_COSINE);
  ASSERT_EQ(again.status, 0) << again.message;
  const matrix query = {4, 0, 0};
  const outcome found = ranked(again.fitted, &query, 1, 3, 1, false);
  ASSERT_EQ(found.status, 0) << found.message;
  EXPECT_EQ(found.indices, (std::vector<int64_t>{0, 1, 2}));
  EXPECT_EQ(found.distances[0], 0.0);
  EXPECT_EQ(found.distances[1], 0.5);
  EXPECT_DOUBLE_EQ(found.distances[2], 1.0);
}

}  // namespace
