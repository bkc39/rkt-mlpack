#pragma once

#include <gtest/gtest.h>

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <memory>
#include <string>
#include <vector>

#include "mlpackrkt.h"

namespace density_entries {

using matrix = std::vector<double>;

struct release {
  void operator()(mlpackrkt_density* fitted) const {
    mlpackrkt_density_free(fitted);
  }
};
using model = std::unique_ptr<mlpackrkt_density, release>;

inline const std::vector<int64_t> kernels = {
    MLPACKRKT_GAUSSIAN, MLPACKRKT_TOPHAT, MLPACKRKT_EPANECHNIKOV,
    MLPACKRKT_EXPONENTIAL, MLPACKRKT_LINEAR};

inline model fit(const matrix& x, int64_t cols) {
  mlpackrkt_call call = {1, {}};
  mlpackrkt_density* fitted = nullptr;
  EXPECT_EQ(
      mlpackrkt_density_fit(&call, x.data(), x.size() / cols, cols, &fitted), 0)
      << call.message;
  return model(fitted);
}

struct rebuilt {
  int status = -1;
  std::string message;
  model fitted;
};

inline rebuilt rebuild(const matrix& x, int64_t cols) {
  mlpackrkt_call call = {1, {}};
  mlpackrkt_density* fitted = nullptr;
  rebuilt result;
  result.status = mlpackrkt_density_rebuild(&call, x.data(), x.size() / cols,
                                            cols, &fitted);
  result.message = call.message;
  result.fitted = model(fitted);
  return result;
}

inline matrix rows_of(const model& fitted, int64_t rows, int64_t cols) {
  mlpackrkt_call call = {1, {}};
  matrix x(rows * cols, -1);
  EXPECT_EQ(mlpackrkt_density_rows(&call, fitted.get(), rows, cols, x.data()),
            0)
      << call.message;
  return x;
}

struct settings {
  int64_t kernel = MLPACKRKT_GAUSSIAN;
  double bandwidth = 1;
  double rtol = 0;
  double log_weight = 0;
};

struct outcome {
  std::string message;
  matrix densities;
};

inline outcome densities(const model& fitted, const matrix& x, int64_t cols,
                         const settings& given, int threads = 4) {
  mlpackrkt_call call = {threads, {}};
  const int64_t rows = x.size() / cols;
  outcome result{"", matrix(rows)};
  if (mlpackrkt_density_log(&call, fitted.get(), x.data(), rows, given.kernel,
                            given.bandwidth, given.rtol, given.log_weight,
                            result.densities.data()))
    result.message = call.message;
  return result;
}

inline double log_value(int64_t kernel, double u) {
  switch (kernel) {
    case MLPACKRKT_GAUSSIAN:
      return -u * u / 2;
    case MLPACKRKT_TOPHAT:
      return std::log(u < 1);
    case MLPACKRKT_EPANECHNIKOV:
      return std::log(std::max(0.0, 1 - u * u));
    case MLPACKRKT_EXPONENTIAL:
      return -u;
    default:
      return std::log(std::max(0.0, 1 - u));
  }
}

inline double log_sum(const matrix& x, const double* query, int64_t cols,
                      const settings& given) {
  matrix logs;
  for (size_t row = 0; row < x.size() / cols; ++row) {
    double squares = 0;
    for (int64_t col = 0; col < cols; ++col)
      squares += std::pow(x[row * cols + col] - query[col], 2);
    logs.push_back(
        log_value(given.kernel, std::sqrt(squares) / given.bandwidth));
  }
  const double most = *std::max_element(logs.begin(), logs.end());
  if (std::isinf(most))
    return most;
  double sum = 0;
  for (const double log : logs)
    sum += std::exp(log - most);
  return given.log_weight + most + std::log(sum);
}

}  // namespace density_entries
