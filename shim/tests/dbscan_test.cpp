#include <gtest/gtest.h>

#include <algorithm>
#include <cmath>
#include <limits>
#include <numeric>
#include <random>
#include <string>
#include <vector>

#include "chains.hpp"
#include "mlpackrkt.h"
#include "small_stack.hpp"

namespace {

using matrix = std::vector<double>;
using labels_type = std::vector<int64_t>;

struct fit {
  mlpackrkt_call call = {1, {}};
  labels_type labels;
  labels_type core;
  int status = -1;
};

fit run(const mlpackrkt_dbscan_options& options, const matrix& x,
        const matrix& weight = {}, int64_t threads = 1) {
  fit result;
  result.call.threads = threads;
  result.labels.assign(options.rows, -2);
  result.core.assign(options.rows, -2);
  int64_t n_core = -2;
  result.status =
      mlpackrkt_dbscan_fit(&result.call, &options, x.data(),
                           weight.empty() ? nullptr : weight.data(),
                           result.labels.data(), result.core.data(), &n_core);
  if (result.status == 0)
    result.core.resize(n_core);
  return result;
}

std::string refusal(const mlpackrkt_dbscan_options& options, const matrix& x,
                    const matrix& weight = {}) {
  const fit result = run(options, x, weight);
  EXPECT_EQ(result.status, 1);
  return result.call.message;
}

// The definition, by every pairwise distance.
fit by_definition(const mlpackrkt_dbscan_options& options, const matrix& x,
                  const matrix& weight) {
  const int64_t rows = options.rows;
  const auto near = [&](int64_t a, int64_t b) {
    double total = 0;
    for (int64_t col = 0; col < options.cols; ++col)
      total +=
          std::pow(x[a * options.cols + col] - x[b * options.cols + col], 2);
    return total <= options.eps * options.eps;
  };
  fit result;
  std::vector<bool> is_core(rows);
  for (int64_t a = 0; a < rows; ++a) {
    double total = 0;
    for (int64_t b = 0; b < rows; ++b)
      if (near(a, b))
        total += weight.empty() ? 1 : weight[b];
    is_core[a] = total >= static_cast<double>(options.min_samples);
    if (is_core[a])
      result.core.push_back(a);
  }
  result.labels.assign(rows, -1);
  int64_t next = 0;
  for (const int64_t first : result.core) {
    if (result.labels[first] >= 0)
      continue;
    labels_type reached = {first};
    result.labels[first] = next;
    while (!reached.empty()) {
      const int64_t a = reached.back();
      reached.pop_back();
      for (int64_t b = 0; is_core[a] && b < rows; ++b) {
        if (result.labels[b] < 0 && near(a, b)) {
          result.labels[b] = next;
          reached.push_back(b);
        }
      }
    }
    ++next;
  }
  return result;
}

// Coordinates on a grid, so that many distances are equal and some are 0. Those
// of tenths are equal up to rounding.
matrix grid_points(std::mt19937_64& generator, int64_t rows, int64_t cols,
                   double per_unit = 4) {
  std::normal_distribution<double> normal(0, 2);
  matrix x(rows * cols);
  for (double& value : x)
    value = std::round(normal(generator) * per_unit) / per_unit;
  return x;
}

// mlpack's DBSCAN marks samples 4 to 6 as noise: 3 borders both clusters.
TEST(DbscanFit, KeepsAClusterThatLosesABorderSample) {
  const fit result = run({8, 1, 4, 2}, {0, 1, 2, 4, 6, 7, 8, 20});
  ASSERT_EQ(result.status, 0) << result.call.message;
  EXPECT_EQ(result.labels, (labels_type{0, 0, 0, 0, 1, 1, 1, -1}));
  EXPECT_EQ(result.core, (labels_type{2, 4}));
}

TEST(DbscanFit, MatchesTheDefinition) {
  std::mt19937_64 generator(1);
  std::uniform_int_distribution<int64_t> weights(-1, 4);
  int64_t clusters = 0;
  int64_t noise = 0;
  for (const int64_t rows : {1, 2, 30, 300}) {
    for (const int64_t cols : {1, 2, 5}) {
      for (const double eps : {0.25, 0.9, 2.5}) {
        for (const int64_t min_samples : {1, 3, 8}) {
          matrix weight(rows);
          for (double& w : weight)
            w = static_cast<double>(weights(generator));
          for (const double per_unit : {4, 10}) {
            const matrix x = grid_points(generator, rows, cols, per_unit);
            for (const matrix& given : {matrix{}, weight}) {
              const mlpackrkt_dbscan_options options = {rows, cols, min_samples,
                                                        eps};
              const fit expected = by_definition(options, x, given);
              const fit result = run(options, x, given);
              ASSERT_EQ(result.status, 0) << result.call.message;
              ASSERT_EQ(result.core, expected.core);
              ASSERT_EQ(result.labels, expected.labels)
                  << rows << "x" << cols << " eps " << eps << " min_samples "
                  << min_samples << (given.empty() ? "" : " weighted");
              for (const int64_t label : result.labels) {
                clusters = std::max(clusters, label + 1);
                noise += label < 0;
              }
            }
          }
        }
      }
    }
  }
  EXPECT_GT(clusters, 10);
  EXPECT_GT(noise, 100);
}

TEST(DbscanFit, GivesOneResultOnAnyNumberOfThreads) {
  std::mt19937_64 generator(2);
  const int64_t rows = 20000;
  const matrix x = grid_points(generator, rows, 2);
  for (const double eps : {0.25, 0.5}) {
    const mlpackrkt_dbscan_options options = {rows, 2, 30, eps};
    const fit alone = run(options, x);
    EXPECT_GT(alone.core.size(), 1000u);
    for (int repeat = 0; repeat < 5; ++repeat) {
      const fit shared = run(options, x, {}, 8);
      ASSERT_EQ(shared.labels, alone.labels);
      ASSERT_EQ(shared.core, alone.core);
    }
  }
}

TEST(DbscanFit, JoinsALongChain) {
  const int64_t rows = 100000;
  matrix x(rows);
  for (int64_t row = 0; row < rows; ++row)
    x[row] = static_cast<double>((row * 7919) % rows);
  const fit result = run({rows, 1, 2, 1}, x, {}, 8);
  ASSERT_EQ(result.status, 0) << result.call.message;
  EXPECT_EQ(result.labels, labels_type(rows, 0));
}

TEST(DbscanFit, AChainFromA512KibThreadIsAClusterAndNoise) {
  for (const chains::chain& c : chains::kDeep) {
    SCOPED_TRACE(testing::Message() << c.count << "x" << c.cols);
    ASSERT_GT(chains::depth_of(c), 2 * mlpackrkt::kShallowDepth);
    const matrix x = c.rows();
    labels_type labels(c.count, -1), core(c.below_1());
    std::fill_n(labels.begin(), c.below_1(), 0);
    std::iota(core.begin(), core.end(), 0);
    fit result;
    small_stack::on_thread(small_stack::kSmallStack, [&] {
      result = run({c.count, c.cols, 3, chains::kReach}, x, {}, 4);
    });
    ASSERT_EQ(result.status, 0) << result.call.message;
    EXPECT_EQ(result.labels, labels);
    EXPECT_EQ(result.core, core);
  }
}

TEST(DbscanFit, RefusesBadInput) {
  const double nan = std::numeric_limits<double>::quiet_NaN();
  const double infinity = std::numeric_limits<double>::infinity();
  EXPECT_EQ(refusal({2, 1, 1, 1}, {0, nan}),
            "X: expected finite values, got +nan.0 at row 1, column 0");
  EXPECT_EQ(refusal({2, 1, 1, 1}, {0, 1e200}),
            "X: the values are too large for their squared distances");
  EXPECT_EQ(refusal({2, 1, 1, 1}, {0, 1}, {1, infinity}),
            "sample-weight: expected finite values, got +inf.0 at row 1, "
            "column 0");
  EXPECT_EQ(refusal({2, 1, 1, 0}, {0, 1}), "eps: expected more than 0");
  EXPECT_EQ(refusal({2, 1, 1, nan}, {0, 1}), "eps: expected more than 0");
  EXPECT_EQ(refusal({2, 1, 2, 1e-171}, {0, 1e-170}),
            "eps: the value is too small for its square");
}

}  // namespace
