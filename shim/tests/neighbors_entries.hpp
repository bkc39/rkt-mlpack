#pragma once

#include <gtest/gtest.h>

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <memory>
#include <random>
#include <string>
#include <vector>

#include "mlpackrkt.h"

namespace neighbors_entries {

using matrix = std::vector<double>;

struct release {
  void operator()(mlpackrkt_neighbors* fitted) const {
    mlpackrkt_neighbors_free(fitted);
  }
};
using model = std::unique_ptr<mlpackrkt_neighbors, release>;

struct outcome {
  int status = -1;
  std::string message;
  matrix distances;
  std::vector<int64_t> indices;
};

inline matrix normal(int64_t rows, int64_t cols, unsigned seed) {
  std::mt19937_64 generator(seed);
  std::normal_distribution<double> draw;
  matrix x(rows * cols);
  for (double& value : x)
    value = draw(generator);
  return x;
}

inline model fit(const matrix& x, int64_t cols,
                 int64_t metric = MLPACKRKT_EUCLIDEAN) {
  mlpackrkt_call call = {1, {}};
  mlpackrkt_neighbors* fitted = nullptr;
  EXPECT_EQ(mlpackrkt_neighbors_fit(&call, x.data(), x.size() / cols, cols,
                                    metric, &fitted),
            0)
      << call.message;
  return model(fitted);
}

struct rebuilt {
  int status = -1;
  std::string message;
  model fitted;
};

inline rebuilt rebuild(const matrix& x, int64_t cols, int64_t metric) {
  mlpackrkt_call call = {1, {}};
  mlpackrkt_neighbors* fitted = nullptr;
  rebuilt result;
  result.status = mlpackrkt_neighbors_rebuild(&call, x.data(), x.size() / cols,
                                              cols, metric, &fitted);
  result.message = call.message;
  result.fitted = model(fitted);
  return result;
}

inline matrix rows_of(const model& fitted, int64_t rows, int64_t cols) {
  mlpackrkt_call call = {1, {}};
  matrix x(rows * cols, -1);
  EXPECT_EQ(mlpackrkt_neighbors_rows(&call, fitted.get(), rows, cols, x.data()),
            0)
      << call.message;
  return x;
}

inline outcome ranked(const model& fitted, const matrix* x, int64_t rows,
                      int64_t k, int64_t threads, bool furthest) {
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

inline outcome nearest(const model& fitted, const matrix* x, int64_t rows,
                       int64_t k, int64_t threads = 1) {
  return ranked(fitted, x, rows, k, threads, false);
}

// The rows within a radius, and in `starts`, where those of each query begin.
struct region {
  outcome found;
  std::vector<int64_t> starts;
};

inline region within(const model& fitted, const matrix* x, int64_t rows,
                     double radius, int64_t threads = 1) {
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

inline double distance(const double* a, const double* b, int64_t cols,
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

}  // namespace neighbors_entries
