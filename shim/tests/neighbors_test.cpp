#include <gtest/gtest.h>

#include <algorithm>
#include <cmath>
#include <limits>
#include <memory>
#include <random>
#include <string>
#include <thread>
#include <vector>

#include "mlpackrkt.h"

namespace {

using matrix = std::vector<double>;

struct release {
  void operator()(mlpackrkt_neighbors* fitted) const {
    mlpackrkt_neighbors_free(fitted);
  }
};
using model = std::unique_ptr<mlpackrkt_neighbors, release>;

matrix normal(int64_t rows, int64_t cols, unsigned seed) {
  std::mt19937_64 generator(seed);
  std::normal_distribution<double> draw;
  matrix x(rows * cols);
  for (double& value : x)
    value = draw(generator);
  return x;
}

struct outcome {
  int status = -1;
  std::string message;
  matrix distances;
  std::vector<int64_t> indices;
};

model fit(const matrix& x, int64_t cols, int64_t metric = MLPACKRKT_EUCLIDEAN) {
  mlpackrkt_call call = {1, {}};
  mlpackrkt_neighbors* fitted = nullptr;
  EXPECT_EQ(mlpackrkt_neighbors_fit(&call, x.data(), x.size() / cols, cols,
                                    metric, &fitted),
            0)
      << call.message;
  return model(fitted);
}

std::string fit_refusal(const matrix& x, int64_t cols,
                        int64_t metric = MLPACKRKT_EUCLIDEAN) {
  mlpackrkt_call call = {1, {}};
  mlpackrkt_neighbors* fitted = nullptr;
  EXPECT_EQ(mlpackrkt_neighbors_fit(&call, x.data(), x.size() / cols, cols,
                                    metric, &fitted),
            1);
  EXPECT_EQ(fitted, nullptr);
  return call.message;
}

outcome ranked(const model& fitted, const matrix* x, int64_t rows, int64_t k,
               int64_t threads, bool furthest) {
  mlpackrkt_call call = {threads, {}};
  outcome result;
  result.distances.assign(rows * k, -1);
  result.indices.assign(rows * k, -1);
  result.status = mlpackrkt_neighbors_ranked(
      &call, fitted.get(), x ? x->data() : nullptr, rows, k, furthest,
      result.distances.data(), result.indices.data());
  result.message = call.message;
  return result;
}

outcome nearest(const model& fitted, const matrix* x, int64_t rows, int64_t k,
                int64_t threads = 1) {
  return ranked(fitted, x, rows, k, threads, false);
}

// The rows within a radius, and in `starts`, where those of each query begin.
struct region {
  outcome found;
  std::vector<int64_t> starts;
};

region within(const model& fitted, const matrix* x, int64_t rows, double radius,
              int64_t threads = 1) {
  mlpackrkt_call call = {threads, {}};
  region result;
  const double* queries = x ? x->data() : nullptr;
  result.starts.assign(rows + 1, -1);
  result.found.status = mlpackrkt_neighbors_count_within(
      &call, fitted.get(), queries, rows, radius, result.starts.data());
  if (result.found.status == 0) {
    result.found.distances.assign(result.starts.back(), -1);
    result.found.indices.assign(result.starts.back(), -1);
    result.found.status = mlpackrkt_neighbors_within(
        &call, fitted.get(), queries, rows, radius, result.starts.data(),
        result.found.distances.data(), result.found.indices.data());
  }
  result.found.message = call.message;
  return result;
}

double distance(const double* a, const double* b, int64_t cols,
                int64_t metric) {
  double total = 0, most = 0, squares = 0, dot = 0, aa = 0, bb = 0;
  for (int64_t col = 0; col < cols; ++col) {
    const double gap = std::abs(a[col] - b[col]);
    total += gap;
    most = std::max(most, gap);
    squares += gap * gap;
    dot += a[col] * b[col];
    aa += a[col] * a[col];
    bb += b[col] * b[col];
  }
  switch (metric) {
    case MLPACKRKT_MANHATTAN:
      return total;
    case MLPACKRKT_CHEBYSHEV:
      return most;
    case MLPACKRKT_COSINE:
      return 1 - dot / std::sqrt(aa * bb);
    default:
      return std::sqrt(squares);
  }
}

// Compares with every distance, sorted. `self` leaves out the query's own row.
void expect_ranked(const outcome& result, const matrix& x,
                   const matrix& queries, int64_t cols, int64_t k,
                   int64_t metric, bool self, bool furthest) {
  ASSERT_EQ(result.status, 0) << result.message;
  const int64_t rows = x.size() / cols;
  for (int64_t query = 0; query < int64_t(queries.size()) / cols; ++query) {
    matrix all;
    for (int64_t row = 0; row < rows; ++row)
      if (!(self && row == query))
        all.push_back(
            distance(&queries[query * cols], &x[row * cols], cols, metric));
    std::sort(all.begin(), all.end());
    if (furthest)
      std::reverse(all.begin(), all.end());
    std::vector<int64_t> seen;
    for (int64_t i = 0; i < k; ++i) {
      const int64_t row = result.indices[query * k + i];
      ASSERT_GE(row, 0);
      ASSERT_LT(row, rows);
      ASSERT_FALSE(self && row == query);
      seen.push_back(row);
      const double got = result.distances[query * k + i];
      ASSERT_NEAR(got, all[i], 1e-12 * (1 + all[i]));
      ASSERT_NEAR(
          distance(&queries[query * cols], &x[row * cols], cols, metric), got,
          1e-12 * (1 + got));
    }
    std::sort(seen.begin(), seen.end());
    ASSERT_EQ(std::unique(seen.begin(), seen.end()), seen.end());
  }
}

void expect_nearest(const outcome& result, const matrix& x,
                    const matrix& queries, int64_t cols, int64_t k,
                    int64_t metric, bool self) {
  expect_ranked(result, x, queries, cols, k, metric, self, false);
}

TEST(Neighbors, AgreesWithEveryDistance) {
  for (const int64_t metric : {MLPACKRKT_EUCLIDEAN, MLPACKRKT_MANHATTAN,
                               MLPACKRKT_CHEBYSHEV, MLPACKRKT_COSINE})
    for (const int64_t cols : {1, 3, 12}) {
      // One column has two directions, which ties half of the rows.
      const matrix x = normal(700, cols, 1), queries = normal(300, cols, 2);
      const model fitted = fit(x, cols, metric);
      for (const int64_t k : {1, 7, 600}) {
        SCOPED_TRACE(testing::Message() << metric << " " << cols << " " << k);
        expect_nearest(nearest(fitted, &queries, 300, k, 3), x, queries, cols,
                       k, metric, false);
        expect_nearest(nearest(fitted, nullptr, 700, k, 3), x, x, cols, k,
                       metric, true);
        expect_ranked(ranked(fitted, &queries, 300, k, 3, true), x, queries,
                      cols, k, metric, false, true);
        expect_ranked(ranked(fitted, nullptr, 700, k, 3, true), x, x, cols, k,
                      metric, true, true);
      }
    }
}

TEST(Neighbors, FindsEveryRow) {
  const matrix x = normal(50, 2, 1);
  const model fitted = fit(x, 2);
  expect_nearest(nearest(fitted, &x, 50, 50), x, x, 2, 50, MLPACKRKT_EUCLIDEAN,
                 false);
  expect_nearest(nearest(fitted, nullptr, 50, 49), x, x, 2, 49,
                 MLPACKRKT_EUCLIDEAN, true);
}

TEST(Neighbors, EqualRowsAreEachOthersNeighbours) {
  const matrix x(60, 1.5);
  const model fitted = fit(x, 2);
  const outcome result = nearest(fitted, nullptr, 30, 4);
  expect_nearest(result, x, x, 2, 4, MLPACKRKT_EUCLIDEAN, true);
  EXPECT_EQ(result.distances, matrix(120, 0));
  expect_ranked(ranked(fitted, nullptr, 30, 4, 1, true), x, x, 2, 4,
                MLPACKRKT_EUCLIDEAN, true, true);
  expect_ranked(ranked(fitted, &x, 30, 30, 1, true), x, x, 2, 30,
                MLPACKRKT_EUCLIDEAN, false, true);
}

TEST(Neighbors, WithinAgreesWithEveryDistance) {
  for (const int64_t metric : {MLPACKRKT_EUCLIDEAN, MLPACKRKT_MANHATTAN,
                               MLPACKRKT_CHEBYSHEV, MLPACKRKT_COSINE})
    for (const int64_t cols : {2, 12})
      for (const double radius : {0.0, 0.1, 1.5, 100.0})
        for (const bool self : {false, true}) {
          SCOPED_TRACE(testing::Message() << metric << " " << cols << " "
                                          << radius << " " << self);
          const matrix x = normal(400, cols, 1);
          const matrix queries = self ? x : normal(200, cols, 2);
          const int64_t rows = queries.size() / cols;
          const region got = within(fit(x, cols, metric),
                                    self ? nullptr : &queries, rows, radius, 3);
          ASSERT_EQ(got.found.status, 0) << got.found.message;
          for (int64_t query = 0; query < rows; ++query) {
            std::vector<std::pair<double, int64_t>> all;
            for (int64_t row = 0; row < 400; ++row) {
              const double apart = distance(&queries[query * cols],
                                            &x[row * cols], cols, metric);
              if (apart <= radius && !(self && row == query))
                all.emplace_back(apart, row);
            }
            std::sort(all.begin(), all.end());
            ASSERT_EQ(got.starts[query + 1] - got.starts[query],
                      int64_t(all.size()));
            for (size_t i = 0; i < all.size(); ++i) {
              ASSERT_NEAR(got.found.distances[got.starts[query] + i],
                          all[i].first, 1e-12 * (1 + all[i].first));
              ASSERT_EQ(got.found.indices[got.starts[query] + i],
                        all[i].second);
            }
          }
        }
}

TEST(Neighbors, WithinCountsTheLimitAndEquals) {
  const matrix x = {3, 0, 0, 0, 0, 0, 0, 4};
  const region got = within(fit(x, 2), nullptr, 4, 3);
  EXPECT_EQ(got.starts, (std::vector<int64_t>{0, 2, 4, 6, 6}));
  EXPECT_EQ(got.found.indices, (std::vector<int64_t>{1, 2, 2, 0, 1, 0}));
  EXPECT_EQ(got.found.distances, (matrix{3, 3, 0, 3, 0, 3}));
}

TEST(Neighbors, WithinRefusesOtherCounts) {
  const matrix x = {0, 1, 2, 9};
  const model fitted = fit(x, 1);
  for (const int64_t fewer : {0, 2}) {
    mlpackrkt_call call = {1, {}};
    std::vector<int64_t> starts = within(fitted, nullptr, 4, 1).starts;
    ASSERT_EQ(starts, (std::vector<int64_t>{0, 1, 3, 4, 4}));
    for (size_t row = fewer + 1; row < starts.size(); ++row)
      --starts[row];
    matrix distances(4, -1);
    std::vector<int64_t> indices(4, -1);
    EXPECT_EQ(mlpackrkt_neighbors_within(&call, fitted.get(), nullptr, 4, 1,
                                         starts.data(), distances.data(),
                                         indices.data()),
              1);
    EXPECT_STREQ(call.message, "X: changed during the search");
    EXPECT_EQ(distances.back(), -1);
    EXPECT_EQ(indices.back(), -1);
  }
}

TEST(Neighbors, ThreadsShareAModel) {
  const matrix x = normal(4000, 3, 1), queries = normal(2000, 3, 2);
  const model fitted = fit(x, 3);
  const outcome alone = nearest(fitted, &queries, 2000, 5);
  const outcome others = nearest(fitted, nullptr, 4000, 5);
  std::vector<std::thread> threads;
  for (int64_t i = 0; i < 8; ++i)
    threads.emplace_back([&, i] {
      const outcome a = nearest(fitted, &queries, 2000, 5, 1 + i % 3);
      const outcome b = nearest(fitted, nullptr, 4000, 5, 1 + i % 3);
      EXPECT_EQ(a.distances, alone.distances);
      EXPECT_EQ(a.indices, alone.indices);
      EXPECT_EQ(b.distances, others.distances);
      EXPECT_EQ(b.indices, others.indices);
    });
  for (std::thread& thread : threads)
    thread.join();
}

TEST(Neighbors, CosineIgnoresLength) {
  const matrix x = {1, 0, 0, 1e-200, 3e100, 3e100}, query = {5e-300, 0};
  const model fitted = fit(x, 2, MLPACKRKT_COSINE);
  const outcome result = nearest(fitted, &query, 1, 3);
  EXPECT_EQ(result.status, 0) << result.message;
  EXPECT_EQ(result.indices, (std::vector<int64_t>{0, 2, 1}));
  EXPECT_EQ(result.distances[0], 0);
  EXPECT_NEAR(result.distances[1], 1 - std::sqrt(0.5), 1e-15);
  EXPECT_NEAR(result.distances[2], 1, 1e-15);
}

TEST(Neighbors, SmallestDistancesAreStillOrdered) {
  matrix x(200);
  for (size_t row = 0; row < x.size(); ++row)
    x[row] = row * 1e-311;
  for (const int64_t metric : {MLPACKRKT_MANHATTAN, MLPACKRKT_CHEBYSHEV}) {
    const model fitted = fit(x, 1, metric);
    const outcome furthest = ranked(fitted, nullptr, 200, 5, 1, true);
    const outcome near = ranked(fitted, &x, 200, 5, 1, false);
    EXPECT_EQ(std::vector<int64_t>(&furthest.indices[0], &furthest.indices[5]),
              (std::vector<int64_t>{199, 198, 197, 196, 195}));
    for (int64_t row = 0; row < 200; ++row) {
      EXPECT_EQ(furthest.indices[5 * row], row < 100 ? 199 : 0);
      EXPECT_EQ(near.indices[5 * row], row);
    }
  }
}

TEST(Neighbors, LimitOfValuesDependsOnTheDistance) {
  const matrix far = {1e200, 0, -1e200, 1};
  const auto distance = [&](int64_t metric) {
    return nearest(fit(far, 2, metric), nullptr, 2, 1).distances[0];
  };
  EXPECT_EQ(distance(MLPACKRKT_MANHATTAN), 2e200);
  EXPECT_EQ(distance(MLPACKRKT_CHEBYSHEV), 2e200);
  EXPECT_EQ(distance(MLPACKRKT_COSINE), 2);

  // Whatever the number of rows.
  matrix wide = normal(10000, 10, 1);
  for (double& value : wide)
    value *= 5e150;
  const outcome result = nearest(fit(wide, 10), nullptr, 10000, 1);
  ASSERT_EQ(result.status, 0) << result.message;
  const matrix same = normal(10000, 10, 1);
  EXPECT_EQ(result.indices, nearest(fit(same, 10), nullptr, 10000, 1).indices);
}

TEST(Neighbors, Refusals) {
  const double nan = std::nan(""), huge = 1e200;
  EXPECT_EQ(fit_refusal({1, nan}, 1),
            "X: expected finite values, got +nan.0 at row 1, column 0");
  EXPECT_EQ(fit_refusal({huge, -huge}, 1),
            "X: the values are too large for their distances");
  for (const int64_t metric :
       {MLPACKRKT_MANHATTAN, MLPACKRKT_CHEBYSHEV, MLPACKRKT_COSINE})
    EXPECT_EQ(fit_refusal({1e308, -1e308}, 1, metric),
              "X: the values are too large for their distances");
  EXPECT_EQ(fit_refusal({1, 1, 0, 0}, 2, MLPACKRKT_COSINE),
            "X: row 1 is all zeros, which has no cosine distance");
  EXPECT_EQ(fit_refusal({1}, 1, 9), "metric: unknown code");

  const matrix x = {0, 1, 2}, bad = {nan}, large = {huge}, zero = {0, 0};
  const model fitted = fit(x, 1);
  EXPECT_EQ(nearest(fitted, &bad, 1, 1).message,
            "X: expected finite values, got +nan.0 at row 0, column 0");
  EXPECT_EQ(nearest(fitted, &large, 1, 1).message,
            "X: the values are too large for their distances");
  EXPECT_EQ(nearest(fitted, &x, 3, 0).message,
            "n-neighbors: expected at least 1");
  EXPECT_EQ(nearest(fitted, &x, 3, 4).message,
            "n-neighbors: more than the fitted rows");
  EXPECT_EQ(nearest(fitted, nullptr, 3, 3).message,
            "n-neighbors: more than the fitted rows");
  EXPECT_EQ(nearest(fit({1, 2}, 2, MLPACKRKT_COSINE), &zero, 1, 1).message,
            "X: row 0 is all zeros, which has no cosine distance");
}

}  // namespace
