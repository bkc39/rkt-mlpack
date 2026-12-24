#include <gtest/gtest.h>

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <limits>
#include <string>
#include <thread>
#include <vector>

#include "mlpackrkt.h"

namespace {

struct boosted {
  int status = -1;
  std::string message;
  mlpackrkt_adaboost* model = nullptr;
  int64_t n_trees = 0, bytes = 0;

  boosted() = default;
  boosted(const boosted&) = delete;
  boosted& operator=(const boosted&) = delete;
  ~boosted() {
    mlpackrkt_adaboost_free(model);
  }
};

struct predicted {
  int status = -1;
  std::string message;
  std::vector<int64_t> labels;
  std::vector<double> probabilities;
};

mlpackrkt_adaboost_options options(int64_t rows, int64_t cols,
                                   int64_t n_estimators, int64_t max_depth = 1,
                                   int64_t n_classes = 2) {
  return {rows, cols, n_classes, n_estimators, MLPACKRKT_GINI, max_depth, 1, 0};
}

void fit(boosted& out, const mlpackrkt_adaboost_options& o,
         const std::vector<double>& x, const std::vector<int64_t>& y) {
  mlpackrkt_call call = {1, {}};
  out.status = mlpackrkt_adaboost_fit(&call, &o, x.data(), y.data(), &out.model,
                                      &out.n_trees, &out.bytes);
  out.message = call.message;
}

std::vector<double> weights(const boosted& fitted) {
  std::vector<double> out(static_cast<size_t>(fitted.n_trees));
  mlpackrkt_call call = {1, {}};
  EXPECT_EQ(mlpackrkt_adaboost_weights(&call, fitted.model, out.data()), 0)
      << call.message;
  return out;
}

predicted predict(const boosted& fitted, const std::vector<double>& x,
                  int64_t cols, int64_t k = 2, int64_t threads = 1) {
  const int64_t rows = static_cast<int64_t>(x.size()) / cols;
  predicted out;
  out.labels.assign(static_cast<size_t>(rows), -1);
  out.probabilities.assign(static_cast<size_t>(rows * k), -1.0);
  mlpackrkt_call call = {threads, {}};
  out.status =
      mlpackrkt_adaboost_predict(&call, fitted.model, x.data(), rows, cols,
                                 out.labels.data(), out.probabilities.data());
  out.message = call.message;
  return out;
}

std::vector<double> line(int64_t n) {
  std::vector<double> x(static_cast<size_t>(n));
  for (int64_t i = 0; i < n; ++i)
    x[static_cast<size_t>(i)] = static_cast<double>(i);
  return x;
}

std::vector<int64_t> halves(int64_t n) {
  std::vector<int64_t> y(static_cast<size_t>(n));
  for (int64_t i = 0; i < n; ++i)
    y[static_cast<size_t>(i)] = i >= n / 2 ? 1 : 0;
  return y;
}

std::vector<int64_t> alternating(int64_t n) {
  std::vector<int64_t> y(static_cast<size_t>(n));
  for (int64_t i = 0; i < n; ++i)
    y[static_cast<size_t>(i)] = i % 2;
  return y;
}

void expect_close(double got, double want, double tolerance) {
  EXPECT_NEAR(got, want, tolerance * std::max(1.0, std::abs(want)));
}

const double kUnanimous = 1 / (1 + std::exp(-2.0));

const std::vector<double> kSix = line(6);
const std::vector<int64_t> kSixLabels = {0, 0, 0, 1, 1, 0};

TEST(AdaBoost, TwoRoundsOnSixRowsAreWorkedByHand) {
  boosted fitted;
  fit(fitted, options(6, 1, 2), kSix, kSixLabels);
  ASSERT_EQ(fitted.status, 0) << fitted.message;
  ASSERT_EQ(fitted.n_trees, 2);
  const std::vector<double> w = weights(fitted);
  expect_close(w[0], std::log(5.0), 1e-15);
  expect_close(w[1], std::log(4.0), 1e-15);
  const predicted out = predict(fitted, kSix, 1);
  ASSERT_EQ(out.status, 0) << out.message;
  EXPECT_EQ(out.labels, (std::vector<int64_t>{0, 0, 0, 1, 1, 1}));
  const double q = 1 / (1 + std::exp(-2 * std::log(1.25) / std::log(20.0)));
  for (size_t row = 0; row < 6; ++row) {
    const double second = row < 3 ? 1 - kUnanimous : q;
    expect_close(out.probabilities[2 * row], 1 - second, 1e-15);
    expect_close(out.probabilities[2 * row + 1], second, 1e-15);
  }
}

TEST(AdaBoost, ATreeRightOnEveryRowIsWeighedAsMlpackDoes) {
  boosted eight;
  fit(eight, options(8, 1, 5), line(8), halves(8));
  ASSERT_EQ(eight.status, 0) << eight.message;
  ASSERT_EQ(eight.n_trees, 1);
  EXPECT_EQ(weights(eight), std::vector<double>{2.0});
  boosted ten;
  fit(ten, options(10, 1, 5), line(10), halves(10));
  ASSERT_EQ(ten.status, 0) << ten.message;
  ASSERT_EQ(ten.n_trees, 2);
  const std::vector<double> w = weights(ten);
  EXPECT_EQ(w[1], 2.0);
  expect_close(w[0], 54 * std::log(2.0), 1e-15);
}

TEST(AdaBoost, OneClassHasProbabilitiesOfOne) {
  boosted fitted;
  fit(fitted, options(4, 1, 5, 1, 1), line(4), {0, 0, 0, 0});
  ASSERT_EQ(fitted.status, 0) << fitted.message;
  EXPECT_EQ(weights(fitted), std::vector<double>{2.0});
  const predicted out = predict(fitted, line(4), 1, 1);
  ASSERT_EQ(out.status, 0) << out.message;
  EXPECT_EQ(out.labels, (std::vector<int64_t>{0, 0, 0, 0}));
  EXPECT_EQ(out.probabilities, (std::vector<double>{1.0, 1.0, 1.0, 1.0}));
}

TEST(AdaBoost, ATreeNoBetterThanChanceIsRefused) {
  boosted fitted;
  fit(fitted, options(4, 2, 5), {0, 0, 0, 1, 1, 0, 1, 1}, {0, 1, 1, 0});
  EXPECT_EQ(fitted.status, 1);
  EXPECT_EQ(fitted.message, "no tree is better than chance");
  EXPECT_EQ(fitted.model, nullptr);
}

TEST(AdaBoost, ALaterTreeNoBetterThanChanceIsKept) {
  boosted fitted;
  fit(fitted, options(8, 1, 5), {0, 0, 0, 0, 1, 1, 1, 1},
      {0, 0, 0, 1, 1, 1, 1, 0});
  ASSERT_EQ(fitted.status, 0) << fitted.message;
  ASSERT_EQ(fitted.n_trees, 5);
  const std::vector<double> w = weights(fitted);
  expect_close(w[0], std::log(3.0), 1e-15);
  for (size_t i = 1; i < 5; ++i)
    EXPECT_LT(std::abs(w[i]), 1e-12) << i;
  const predicted out = predict(fitted, {0, 1}, 1);
  ASSERT_EQ(out.status, 0) << out.message;
  EXPECT_EQ(out.labels, (std::vector<int64_t>{0, 1}));
}

TEST(AdaBoost, DeepTreesFitPredictAndFree) {
  boosted fitted;
  fit(fitted, options(3000, 1, 2, 0), line(3000), alternating(3000));
  ASSERT_EQ(fitted.status, 0) << fitted.message;
  const predicted out = predict(fitted, line(3000), 1);
  ASSERT_EQ(out.status, 0) << out.message;
  EXPECT_EQ(out.labels, alternating(3000));
}

TEST(AdaBoost, BytesCountEveryNode) {
  boosted six;
  fit(six, options(6, 1, 2), kSix, kSixLabels);
  ASSERT_EQ(six.status, 0) << six.message;
  EXPECT_GE(six.bytes, 6 * 200);
  EXPECT_LE(six.bytes, 6 * 1000 + 4096);
  boosted chain;
  fit(chain, options(1000, 1, 1, 0), line(1000), alternating(1000));
  ASSERT_EQ(chain.status, 0) << chain.message;
  EXPECT_GE(chain.bytes, 1999 * 200);
  EXPECT_LE(chain.bytes, 1999 * 1000 + 4096);
}

TEST(AdaBoost, ThreadsShareAModel) {
  std::vector<double> x(400);
  std::vector<int64_t> y(200);
  for (size_t row = 0; row < 200; ++row) {
    x[2 * row] = std::sin(static_cast<double>(row));
    x[2 * row + 1] = std::cos(static_cast<double>(3 * row));
    y[row] = x[2 * row] + x[2 * row + 1] > 0.3 ? 1 : 0;
  }
  boosted fitted;
  fit(fitted, options(200, 2, 20, 2), x, y);
  ASSERT_EQ(fitted.status, 0) << fitted.message;
  const predicted alone = predict(fitted, x, 2);
  ASSERT_EQ(alone.status, 0) << alone.message;
  std::vector<predicted> shared(4);
  std::vector<std::thread> threads;
  for (int64_t t = 0; t < 4; ++t)
    threads.emplace_back([&, t] {
      shared[static_cast<size_t>(t)] = predict(fitted, x, 2, 2, t + 1);
    });
  for (std::thread& thread : threads)
    thread.join();
  for (const predicted& out : shared) {
    EXPECT_EQ(out.status, 0) << out.message;
    EXPECT_EQ(out.labels, alone.labels);
    EXPECT_EQ(out.probabilities, alone.probabilities);
  }
}

TEST(AdaBoost, FreeingNoModelDoesNothing) {
  mlpackrkt_adaboost_free(nullptr);
}

TEST(AdaBoost, Refusals) {
  const auto refused = [](const mlpackrkt_adaboost_options& o,
                          const std::vector<double>& x,
                          const std::vector<int64_t>& y) {
    boosted fitted;
    fit(fitted, o, x, y);
    EXPECT_EQ(fitted.status, 1);
    EXPECT_EQ(fitted.model, nullptr);
    return fitted.message;
  };
  EXPECT_EQ(refused(options(2, 1, 0), {0, 1}, {0, 1}),
            "n-estimators: expected at least 1");
  EXPECT_EQ(refused(options(2, 1, 1, 1, 0), {0, 1}, {0, 0}),
            "n-classes: expected at least 1");
  EXPECT_EQ(refused(options(1, 1, 1), {0}, {2}),
            "y: expected codes from 0 to 1, got 2 at row 0");
  EXPECT_EQ(refused(options(2, 1, 1),
                    {std::numeric_limits<double>::quiet_NaN(), 1}, {0, 1}),
            "X: expected finite values, got +nan.0 at row 0, column 0");
  boosted fitted;
  fit(fitted, options(6, 1, 2), kSix, kSixLabels);
  ASSERT_EQ(fitted.status, 0) << fitted.message;
  const predicted wide = predict(fitted, {0, 1}, 2);
  EXPECT_EQ(wide.status, 1);
  EXPECT_EQ(wide.message, "X: expected 1 columns, got 2");
  const predicted infinite =
      predict(fitted, {std::numeric_limits<double>::infinity()}, 1);
  EXPECT_EQ(infinite.status, 1);
  EXPECT_EQ(infinite.message,
            "X: expected finite values, got +inf.0 at row 0, column 0");
}

}  // namespace
