#include <gtest/gtest.h>

#include <cstdint>
#include <cstring>
#include <limits>
#include <mlpack/core.hpp>
#include <random>
#include <string>
#include <vector>

#include "mlpackrkt.h"
#include "neighbors_entries.hpp"

namespace {

using neighbors_entries::fit;
using neighbors_entries::matrix;
using neighbors_entries::model;
using neighbors_entries::outcome;
using neighbors_entries::ranked;
using neighbors_entries::region;
using neighbors_entries::within;

constexpr int64_t kCols = 3;
constexpr int64_t kMetrics[] = {MLPACKRKT_EUCLIDEAN, MLPACKRKT_MANHATTAN,
                                MLPACKRKT_CHEBYSHEV, MLPACKRKT_COSINE};

matrix normal(int64_t rows, int64_t cols, unsigned seed) {
  std::mt19937_64 generator(seed);
  std::normal_distribution<double> draw;
  matrix x(rows * cols);
  for (double& value : x)
    value = draw(generator);
  return x;
}

std::vector<uint64_t> bits(const matrix& x) {
  std::vector<uint64_t> out(x.size());
  if (!x.empty())
    std::memcpy(out.data(), x.data(), x.size() * sizeof(double));
  return out;
}

matrix rows_of(const model& fitted, int64_t rows, int64_t cols) {
  mlpackrkt_call call = {1, {}};
  matrix x(rows * cols, -1);
  EXPECT_EQ(mlpackrkt_neighbors_rows(&call, fitted.get(), rows, cols, x.data()),
            0)
      << call.message;
  return x;
}

struct rebuilt {
  int status = -1;
  std::string message;
  model fitted;
};

rebuilt rebuild(const matrix& x, int64_t cols, int64_t metric) {
  mlpackrkt_call call = {1, {}};
  mlpackrkt_neighbors* fitted = nullptr;
  rebuilt result;
  result.status = mlpackrkt_neighbors_rebuild(&call, x.data(), x.size() / cols,
                                              cols, metric, &fitted);
  result.message = call.message;
  result.fitted = model(fitted);
  return result;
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
  mlpackrkt_call call = {1, {}};
  matrix out(rows * kCols);
  EXPECT_EQ(mlpackrkt_neighbors_rows(&call, fit(x, kCols).get(), rows - 1,
                                     kCols, out.data()),
            1);
  EXPECT_STREQ(call.message, "x: expected the shape of the fitted rows");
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
